Steps to execute the Steamlit program:

1. Ensure Python is installed and pip install is available.
2. Install the uv package manager by running the following command: pip install uv
3. Open a terminal and navigate to the project directory.
4. Run the following command to create the virtual environment and install all required dependencies: uv sync
5. Activate the virtual enviroment:
- Windows (Command Prompt): .venv\Scripts\activate
- Ubuntu / Linux / macOS: source .venv/bin/activate
6. Launch the Streamlit application: streamlit run streamlit_app.py
7. If this method does not work, a requirements.txt file is provided for manual dependency installation.