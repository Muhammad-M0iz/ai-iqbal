# AI Project - Iqbal GPT

This is a Gradio-based web application that uses a GPT language model trained on Allama Iqbal's poetry and writings to generate text.

## Prerequisites

- Python 3.8 or higher
- Windows OS (with PowerShell)

## Installation

1. **Create a virtual environment** (if not already done):
   ```powershell
   python -m venv .venv
   ```

2. **Activate the virtual environment**:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
   If you encounter an execution policy error, run:
   ```powershell
   Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser -Force
   ```
   Then activate again.

3. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

## How to Run the Application

1. Ensure the virtual environment is activated (see Installation step 2).

2. Run the application:
   ```powershell
   python app.py
   ```

3. Open your web browser and go to the URL displayed in the terminal (usually `http://127.0.0.1:7860` or similar).

4. Use the Gradio interface to generate text based on the trained model.

## Notes

- The model weights are loaded from `models/iqbal_gpt_final.pth`. Ensure this file exists.
- If you encounter GPU-related issues, the app will fall back to CPU.
- To stop the application, press `Ctrl+C` in the terminal.
