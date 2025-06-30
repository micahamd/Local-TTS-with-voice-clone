import tkinter as tk
from tkinter import filedialog, ttk
import sounddevice as sd
from chatterbox.tts import ChatterboxTTS
import soundfile as sf
import asyncio
import numpy as np
import warnings
import threading
from queue import Queue, Empty
import torch

warnings.filterwarnings("ignore", category=DeprecationWarning)

class ChatterboxGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Chatterbox GUI")
        self.root.configure(bg="#F0F0F0")
        self.root.geometry("800x1200")

        # --- Threading & Events ---
        self.audio_thread = None
        self.gui_queue = Queue()
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.pause_event.set() # Set to True by default (not paused)



        # --- UI Elements ---
        main_frame = tk.Frame(root, bg="#F0F0F0", padx=10, pady=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Text input with character counter
        tk.Label(main_frame, text="Enter text:", font=("Helvetica", 12, "bold"), bg="#F0F0F0").pack(anchor="w")
        self.text_box = tk.Text(main_frame, height=10, wrap=tk.WORD)
        self.text_box.pack(fill=tk.X, expand=True)
        
        # Optional file upload
        tk.Button(main_frame, text="Load Text From File", command=self.load_text_file).pack(pady=(5, 10))

        # Reference Audio
        self.ref_audio_path = tk.StringVar()
        tk.Label(main_frame, text="Reference Audio (for voice cloning):", bg="#F0F0F0").pack(anchor="w", pady=(10,0))
        tk.Entry(main_frame, textvariable=self.ref_audio_path, state='readonly').pack(fill=tk.X)
        tk.Button(main_frame, text="Load Reference Audio", command=self.load_ref_audio).pack(pady=(5, 10))

        tk.Label(main_frame, text="Or select a default voice:", bg="#F0F0F0").pack(anchor="w", pady=(10,0))
        self.default_voices = ["Default Voice"] # Placeholder, will be updated if multiple exist
        self.default_voice_combobox = ttk.Combobox(main_frame, textvariable=tk.StringVar(), values=self.default_voices, state='disabled')
        self.default_voice_combobox.set(self.default_voices[0])
        self.default_voice_combobox.pack(fill=tk.X)

        # Sliders
        tk.Label(main_frame, text="Exaggeration:", bg="#F0F0F0").pack(anchor="w", pady=(10,0))
        self.exaggeration_scale = tk.Scale(main_frame, from_=0.25, to=2.0, resolution=0.05, orient=tk.HORIZONTAL)
        self.exaggeration_scale.set(0.5)
        self.exaggeration_scale.pack(fill=tk.X)

        tk.Label(main_frame, text="CFG/Pace:", bg="#F0F0F0").pack(anchor="w", pady=(10,0))
        self.cfg_scale = tk.Scale(main_frame, from_=0.0, to=1.0, resolution=0.05, orient=tk.HORIZONTAL)
        self.cfg_scale.set(0.5)
        self.cfg_scale.pack(fill=tk.X)

        # Auto-play option
        self.auto_play_var = tk.BooleanVar(value=True)
        self.auto_play_checkbox = tk.Checkbutton(main_frame, text="Auto-play audio chunks as they're generated",
                                                variable=self.auto_play_var, bg="#F0F0F0")
        self.auto_play_checkbox.pack(anchor="w", pady=(10,0))

        # Action buttons frame
        action_frame = tk.Frame(main_frame, bg="#F0F0F0")
        action_frame.pack(fill=tk.X, pady=(20, 10))

        self.generate_button = tk.Button(action_frame, text="Generate", command=self.start_generation)
        self.generate_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        self.pause_button = tk.Button(action_frame, text="Pause", command=self.toggle_pause, state=tk.DISABLED)
        self.pause_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

        self.stop_button = tk.Button(action_frame, text="Stop", command=self.stop_audio, bg="#FFC0CB", state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        
        # Progress and status
        self.status_label = tk.Label(main_frame, text="Status: Ready", anchor="w", bg="#F0F0F0")
        self.status_label.pack(fill=tk.X, pady=(10,0))

        self.progress_bar = ttk.Progressbar(main_frame, orient="horizontal", mode="determinate")
        self.progress_bar.pack(fill=tk.X, pady=(5, 10))

        # Frame for individual audio chunks
        self.chunks_frame = tk.Frame(main_frame, bg="#F0F0F0")
        self.chunks_frame.pack(fill=tk.BOTH, expand=True, pady=(10,0))

        self.chunks_canvas = tk.Canvas(self.chunks_frame, bg="#F0F0F0")
        self.chunks_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.chunks_scrollbar = ttk.Scrollbar(self.chunks_frame, orient="vertical", command=self.chunks_canvas.yview)
        self.chunks_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.chunks_canvas.configure(yscrollcommand=self.chunks_scrollbar.set)
        self.chunks_canvas.bind('<Configure>', lambda e: self.chunks_canvas.configure(scrollregion = self.chunks_canvas.bbox("all")))

        self.chunks_inner_frame = tk.Frame(self.chunks_canvas, bg="#F0F0F0")
        self.chunks_canvas.create_window((0, 0), window=self.chunks_inner_frame, anchor="nw")

        # Audio control buttons
        audio_control_frame = tk.Frame(main_frame, bg="#F0F0F0")
        audio_control_frame.pack(fill=tk.X, pady=(10, 5))

        self.combine_save_button = tk.Button(audio_control_frame, text="Combine and Save All Audio", command=self._combine_and_save_all, state=tk.DISABLED)
        self.combine_save_button.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))

        self.stop_all_audio_button = tk.Button(audio_control_frame, text="Stop All Audio", command=self._stop_playback, bg="#FFE4E1")
        self.stop_all_audio_button.pack(side=tk.RIGHT)

        self.audio_chunks = [] # Stores (chunk_id, text_chunk, audio_data, sample_rate, ui_frame) tuples
        self.chunk_counter = 0 # Unique identifier for each chunk

        # Initialize Chatterbox
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = None
        self.load_model()
        
        # Start queue checker
        self.root.after(100, self.check_queue)

    def load_model(self):
        self.status_label.config(text="Status: Loading model...")
        self.root.update()
        try:
            self.model = ChatterboxTTS.from_pretrained(self.device)
            if self.model.conds is not None:
                self.default_voice_combobox.config(state='readonly')
                self.status_label.config(text="Status: Model loaded. Default voice available.")
            else:
                self.status_label.config(text="Status: Model loaded. No default voice - reference audio required.")
        except Exception as e:
            self.status_label.config(text=f"Status: Error loading model - {e}")

    def _chunk_text(self, text, chunk_size=200):
        """Splits text into chunks for stable processing."""
        words = text.split(' ')
        if len(words) <= chunk_size:
            return [text]
        
        chunks = []
        current_chunk = []
        for word in words:
            current_chunk.append(word)
            if len(current_chunk) >= chunk_size:
                chunks.append(' '.join(current_chunk))
                current_chunk = []
        
        if current_chunk:
            chunks.append(' '.join(current_chunk))
            
        return [c for c in chunks if c.strip()]

    def start_generation(self):
        """Prepares and starts the audio generation thread."""
        if self.audio_thread and self.audio_thread.is_alive():
            return

        text = self.text_box.get("1.0", tk.END).strip()
        if not text:
            self.status_label.config(text="Status: Error - Text box is empty.")
            return

        # Check if we have either a reference audio file OR we can use the default voice
        has_ref_audio = bool(self.ref_audio_path.get())
        can_use_default = self.model and self.model.conds is not None

        if not has_ref_audio and not can_use_default:
            self.status_label.config(text="Status: Error - Please select a reference audio file or ensure default voice is available.")
            return

        self.stop_event.clear()
        self.pause_event.set() # Ensure it's unpaused at start

        self.generate_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.pause_button.config(state=tk.NORMAL, text="Pause")
        self.status_label.config(text="Status: Preparing...")
        self.progress_bar['value'] = 0

        # Retrieve settings
        # Only use audio_prompt_path if a reference audio file is selected
        audio_prompt_path = self.ref_audio_path.get() if self.ref_audio_path.get() else None

        settings = {
            "text": text,
            "audio_prompt_path": audio_prompt_path,
            "exaggeration": float(self.exaggeration_scale.get()),
            "cfg_weight": float(self.cfg_scale.get()),
            "save_option": True # Always save for now
        }

        self.audio_thread = threading.Thread(target=self.process_audio, args=(settings,))
        self.audio_thread.start()

    def stop_audio(self):
        """Signals the audio thread to stop."""
        if not (self.audio_thread and self.audio_thread.is_alive()):
            self.status_label.config(text="Status: Ready")
            return
        self._reset_ui()

        self.status_label.config(text="Status: Stopping...")
        self.stop_event.set()
        sd.stop()

    def toggle_pause(self):
        """Toggles the pause state of the generation thread."""
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.pause_button.config(text="Resume")
            self.status_label.config(text="Status: Paused")
        else:
            self.pause_event.set()
            self.pause_button.config(text="Pause")
            self.status_label.config(text="Status: Resuming...")

    def load_text_file(self):
        path = filedialog.askopenfilename(filetypes=[("Text Files", "*.txt")])
        if path:
            with open(path, 'r', encoding='utf-8') as f:
                self.text_box.delete("1.0", tk.END)
                self.text_box.insert(tk.END, f.read())
            self.status_label.config(text="Status: Text file loaded.")

    def load_ref_audio(self):
        path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3")])
        if path:
            self.ref_audio_path.set(path)
            self.default_voice_combobox.config(state='disabled')
        else:
            if self.model.conds is not None:
                self.default_voice_combobox.config(state='readonly')

    def process_audio(self, settings):
        """The core audio processing function (runs in a thread)."""
        text = settings["text"]
        chunks = self._chunk_text(text)
        self.gui_queue.put(("progress_max", len(chunks)))

        sample_rate = None

        for i, chunk in enumerate(chunks):
            self.pause_event.wait()
            if self.stop_event.is_set():
                break

            self.gui_queue.put(("status", f"Processing chunk {i+1}/{len(chunks)}..."))
            
            if not chunk.strip():
                self.gui_queue.put(("progress_step", 1))
                continue

            try:
                # Prepare generation parameters
                gen_params = {
                    "exaggeration": settings["exaggeration"],
                    "temperature": 0.8, # Default value
                    "cfg_weight": settings["cfg_weight"],
                    "min_p": 0.05, # Default value
                    "top_p": 1.0, # Default value
                    "repetition_penalty": 1.2 # Default value
                }

                # Only add audio_prompt_path if we have a reference audio file
                if settings["audio_prompt_path"]:
                    gen_params["audio_prompt_path"] = settings["audio_prompt_path"]

                wav = self.model.generate(chunk, **gen_params)
                sr = self.model.sr
                # Ensure we have a numpy array for audio playback
                if hasattr(wav, 'squeeze'):
                    samples = wav.squeeze(0).detach().cpu().numpy()
                else:
                    samples = wav

                if sample_rate is None:
                    sample_rate = sr

                self.gui_queue.put(("add_chunk", chunk, samples, sr))

            except Exception as e:
                self.gui_queue.put(("error", f"Error on chunk {i+1}: {e}"))
                break
            
            self.gui_queue.put(("progress_step", 1))

        self.gui_queue.put(("done", "Processing finished."))



    def check_queue(self):
        """Periodically checks the queue for messages from the worker thread."""
        try:
            while True:
                message = self.gui_queue.get_nowait()
                msg_type, *payload = message
                
                if msg_type == "status":
                    self.status_label.config(text=f"Status: {payload[0]}")
                elif msg_type == "progress_max":
                    self.progress_bar['maximum'] = payload[0]
                elif msg_type == "progress_step":
                    self.progress_bar.step(payload[0])
                elif msg_type == "error":
                    self.status_label.config(text=f"Status: Error - {payload[0]}")
                    self._reset_ui()
                elif msg_type == "add_chunk":
                    text_chunk, audio_data, sr = payload
                    self._add_chunk_to_ui(text_chunk, audio_data, sr)
                elif msg_type == "done":
                    self.status_label.config(text=f"Status: {payload[0]}")
                    self.combine_save_button.config(state=tk.NORMAL)
                    self.generate_button.config(state=tk.NORMAL)
                    self.stop_button.config(state=tk.DISABLED)
                    self.pause_button.config(state=tk.DISABLED)

        except Empty:
            pass
        finally:
            self.root.after(100, self.check_queue)

    def _reset_ui(self):
        """Resets UI controls to their initial state after a task."""
        self.generate_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.pause_button.config(state=tk.DISABLED)
        self.progress_bar['value'] = 0
        for widget in self.chunks_inner_frame.winfo_children():
            widget.destroy()
        self.audio_chunks = []
        self.chunk_counter = 0  # Reset chunk counter
        self.combine_save_button.config(state=tk.DISABLED)

    def _add_chunk_to_ui(self, text_chunk, audio_data, sr):
        # Generate unique ID for this chunk
        chunk_id = self.chunk_counter
        self.chunk_counter += 1

        chunk_frame = tk.Frame(self.chunks_inner_frame, bd=2, relief="groove", padx=5, pady=5, bg="#F0F0F0")
        chunk_frame.pack(fill=tk.X, pady=2)

        text_label = tk.Label(chunk_frame, text=text_chunk, wraplength=500, justify=tk.LEFT, bg="#F0F0F0")
        text_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        button_frame = tk.Frame(chunk_frame, bg="#F0F0F0")
        button_frame.pack(side=tk.RIGHT)

        # Create play and stop buttons
        play_button = tk.Button(button_frame, text="Play", state=tk.NORMAL)
        play_button.pack(side=tk.LEFT, padx=2)

        stop_button = tk.Button(button_frame, text="Stop", state=tk.DISABLED, command=self._stop_playback)
        stop_button.pack(side=tk.LEFT, padx=2)

        # Configure play button command with button references
        play_button.config(command=lambda: threading.Thread(
            target=self._play_chunk,
            args=(audio_data, sr, play_button, stop_button),
            daemon=True
        ).start())

        delete_button = tk.Button(button_frame, text="Delete", command=lambda cid=chunk_id: self._delete_chunk(cid))
        delete_button.pack(side=tk.LEFT, padx=2)

        self.audio_chunks.append((chunk_id, text_chunk, audio_data, sr, chunk_frame))
        self.chunks_canvas.update_idletasks()
        self.chunks_canvas.config(scrollregion=self.chunks_canvas.bbox("all"))

        # Automatically play the chunk as it's generated if auto-play is enabled
        if self.auto_play_var.get():
            threading.Thread(target=self._play_chunk, args=(audio_data, sr, play_button, stop_button), daemon=True).start()

    def _play_chunk(self, audio_data, sr, play_button=None, stop_button=None):
        try:
            # Ensure audio_data is a numpy array
            if hasattr(audio_data, 'numpy'):
                audio_data = audio_data.numpy()
            elif hasattr(audio_data, 'detach'):
                audio_data = audio_data.detach().cpu().numpy()

            # Update button states if provided
            if play_button:
                play_button.config(state=tk.DISABLED)
            if stop_button:
                stop_button.config(state=tk.NORMAL)

            # Play the audio
            sd.play(audio_data, sr)
            sd.wait()

            # Reset button states when playback finishes
            if play_button:
                play_button.config(state=tk.NORMAL)
            if stop_button:
                stop_button.config(state=tk.DISABLED)

        except Exception as e:
            self.status_label.config(text=f"Status: Error playing audio - {e}")
            # Reset button states on error
            if play_button:
                play_button.config(state=tk.NORMAL)
            if stop_button:
                stop_button.config(state=tk.DISABLED)

    def _stop_playback(self):
        """Stop any currently playing audio."""
        try:
            sd.stop()
        except Exception as e:
            print(f"Error stopping playback: {e}")

    def _delete_chunk(self, chunk_id):
        # Find and remove the chunk by ID
        chunk_to_remove = None
        for chunk in self.audio_chunks:
            if chunk[0] == chunk_id:  # chunk[0] is the chunk_id
                chunk_to_remove = chunk
                break

        if chunk_to_remove:
            # Destroy the UI frame
            chunk_frame = chunk_to_remove[4]  # chunk[4] is the ui_frame
            chunk_frame.destroy()

            # Remove from the list
            self.audio_chunks.remove(chunk_to_remove)

            # Update canvas
            self.chunks_canvas.update_idletasks()
            self.chunks_canvas.config(scrollregion=self.chunks_canvas.bbox("all"))

    def _combine_and_save_all(self):
        if not self.audio_chunks:
            self.status_label.config(text="Status: No audio chunks to combine.")
            return

        all_samples = []
        sample_rate = None

        # Updated to work with new tuple structure: (chunk_id, text_chunk, audio_data, sr, ui_frame)
        for _, _, audio_data, sr, _ in self.audio_chunks:
            if sample_rate is None:
                sample_rate = sr
            elif sample_rate != sr:
                self.status_label.config(text="Status: Error - Mismatched sample rates in chunks.")
                return
            all_samples.append(audio_data)

        full_audio = np.concatenate(all_samples)

        filepath = filedialog.asksaveasfilename(
            defaultextension=".wav",
            filetypes=[("WAV Audio", "*.wav"), ("All Files", "*.*")]
        )
        if filepath:
            sf.write(filepath, full_audio, sample_rate)
            self.status_label.config(text=f"Status: Saved to {filepath}")
        else:
            self.status_label.config(text="Status: Save cancelled.")

if __name__ == "__main__":
    root = tk.Tk()
    gui = ChatterboxGUI(root)
    root.mainloop()