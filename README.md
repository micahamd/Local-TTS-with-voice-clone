# Chatterbox GUI

This is a graphical user interface for the `chatterbox-tts` model, enabling powerful and intuitive local text-to-speech and voice cloning.

## Acknowledgements

This tool is built upon the excellent `chatterbox-tts` library. All credit for the underlying text-to-speech model goes to its creators.

## Key Features

*   **Local Voice Cloning**: Clone any voice by simply providing a short reference audio file (`.wav` or `.mp3`).
*   **Automatic Section Parsing**: The input text is automatically split into smaller chunks. This preserves audio quality across long passages and prevents degradation.
*   **Granular Control**: Each generated audio chunk can be individually reviewed, re-generated, or deleted, allowing for fine-tuned edits and corrections.
*   **Real-time Generation**: Audio chunks are generated and can be played back as they become available, without waiting for the entire text to be processed.
*   **Adjustable Parameters**: Easily control voice characteristics like exaggeration and pace (CFG) through simple sliders.
*   **Combine and Export**: Once you are satisfied with all the audio chunks, you can combine them into a single high-quality `.wav` file.

## How to Use

1.  **Install Dependencies**:
    Install the required Python libraries using pip:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the Application**:
    Execute the script from your terminal:
    ```bash
    python chatterbox_gui.py
    ```

3.  **Enter Text**:
    Type or paste the text you wish to convert to speech into the main text box. You can also load text from a `.txt` file.

4.  **Provide a Voice**:
    *   **For Voice Cloning**: Click "Load Reference Audio" and select a `.wav` or `.mp3` file of the voice you want to clone.
    *   **Default Voice**: If the loaded model supports it, a default voice option will be available.

5.  **Adjust Settings**:
    *   **Exaggeration**: Controls the expressiveness of the voice.
    *   **CFG/Pace**: Influences the speaking rate and adherence to the text.

6.  **Generate Audio**:
    Click the "Generate" button. The application will begin processing the text chunk by chunk.

7.  **Review and Edit**:
    As each audio chunk is generated, it will appear in the list. You can:
    *   **Play**: Listen to an individual chunk.
    *   **Stop**: Stop the playback of a chunk.
    *   **Delete**: Remove a chunk you are not happy with.

8.  **Save the Final Audio**:
    After all chunks are generated and you are satisfied with the result, click "Combine and Save All Audio" to export the complete audio as a single `.wav` file.
