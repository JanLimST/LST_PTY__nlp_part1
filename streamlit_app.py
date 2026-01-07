# --------- Initialization ---------
# Library
import os
import streamlit as st
import backend as bck
import pandas as pd

parent_dir = os.path.dirname(os.path.abspath(__file__))

# Page config for better width
st.set_page_config(layout='wide')


# Load unigram, bigram, Kneser-Ney Smoothing probability dictionary, and cache
@st.cache_resource
def cache_dict():
    return bck.load_dict('dependency')

unigram_dict, bigram_dict, bigram_kn_df = cache_dict()


# --------- Functions Setup ---------
def process_text():

    # Store user input
    input = st.session_state.text_input

    with st.spinner('Analysing...'):

        # Spelling check pipeline
        final_df = bck.spell_check_pipeline(input, unigram_dict, bigram_dict, bigram_kn_df)

        # Setup error type for different highlight
        final_df['error_type'] = 'none'
        final_df.loc[final_df['rwe_suggestion'].notna(), 'error_type'] = 'rwe'
        final_df.loc[final_df['nwe_suggestion'].notna(), 'error_type'] = 'nwe'

        # Save final_df
        st.session_state.processed_df = final_df
        
        # change session state to result
        st.session_state.page = 'result'



# --------- User Interface ---------
# Setting screen status
st.session_state.setdefault('page', 'input')
st.session_state.setdefault('spell_check', None)

# Title
st.title('CT052-3-M-NLP NLP Assignment - Spelling Check Tool')


# Side bar
st.sidebar.image(os.path.join(parent_dir, 'apu_logo.png'), width=150)

st.sidebar.divider()

# Setup the sidebar title
st.sidebar.title('Introduction')

# Add instructions
st.sidebar.markdown('''
This is a tool to perform spelling error detection and correction for domain of corruption and financial crime. 
''')

st.sidebar.title('Instruction')
st.sidebar.markdown('''
**1. Enter Text**
\nEnter the text in the input box for spelling check.

**2. Execute**
\nClick “Spelling check” button to begin spelling check.

**3. Review**
\nEach word error detected will be presented from left to right. Word consisting real-word error is highlighted in Red, while word consisting non-word error is highlighted in Orange. 

**4. Fix**
\nCorrections are suggested in the drop-down list. Select preferred correction.

**5. Apply**
\nClick “Apply correction” button to apply the correction.

**6. Completion**
\nOnce all errors have been correct, a button will appear for you to download corrected text in .txt format.

**7. Restart process**
\nAt any point of time, you may click “Start over” button to return to Stage 1.
''')



# Define markdown
st.markdown("""
    <style>
            
    div.stButton > button {
        background-color: #323232;
        color: white;
    }
            
    div.stDownloadButton > button {
        background-color: #1c4d8d;
        color: white;
    }
    
    .result_area {
        font-size: 1.1rem;
        line-height: 1.8;
        white-space: pre-wrap !important;;
        border: 3px #000000;
        background-color: #eeeeee;
        margin-bottom: 40px;
    }
            
    .rwe {
        background-color: #fa6868;
        padding: 2px 4px;
        border-radius: 4px;
    }
            
    .nwe {
        background-color: #faaC68;
        padding: 2px 4px;
        border-radius: 4px;
    }
    </style>
    """
    , unsafe_allow_html=True)


# --------- Interaction ---------
# If current state is 'input'
if st.session_state.page == 'input':

    # Get maximum 500 characters input
    st.text_area(
        'Please enter text for spelling check.' 
        ,height=200
        ,max_chars=500
        ,key='text_input'
    )

    # If button clicked, process input data
    if st.button('Spelling check'):
        if st.session_state.text_input.strip():
            process_text()
            st.rerun()
        # If no input, show warning
        else:
            st.warning('No text inserted. Please enter some text.')

# If current state is result
elif st.session_state.page == 'result':

    # Read result
    df = st.session_state.processed_df

    # Insert an area to display result
    result_area = "<div class='result_area'>"

    # Load the token to result area
    for index, row in df.iterrows():

        # store token and corresponding space
        token = row['original_token'] if pd.notna(row['original_token']) else ''
        space = row['space'] if pd.notna(row['space']) else ''

        # if token is real word error, change display colour
        if row['error_type'] == 'rwe':
            result_area += f"<span class='rwe'>{token}</span>{space}"
        # if token is non-word error, change display colour
        elif row['error_type'] == 'nwe':
            result_area += f"<span class='nwe'>{token}</span>{space}"
        # else as display by default
        else:
            result_area += f'{token}{space}'

    result_area += '</div>'

    st.markdown(result_area, unsafe_allow_html=True)

    # select rows with error
    error_rows = df[df['error_type'] != 'none']

    # button position
    pos1, pos2, pos3 = st.columns([4, 6, 2])
    
    if not error_rows.empty:

        row = error_rows.iloc[0]

        # Set default    
        st.session_state.setdefault(f'cand_{row['token_id']}', row['original_token'])

        # Get candidate list
        cand_option = row['rwe_suggestion'] if row['error_type']=='rwe' else row['nwe_suggestion']
        # Change the candidate to ignore if the candidate is the word itself
        cand_option = list(cand_option)
        cand_option[-1] = '(ignore)'

        #  Create label
        if row['error_type'] == 'rwe':
            st.markdown(
                f"<span style='font-size:20px; font-weight:bold;'>{row['original_token']}</span>: Real word spelling error detected.<br> Click the dropdown to select suggested candidates:",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<span style='font-size:20px; font-weight:bold;'>{row['original_token']}</span>: Non-word spelling error detected.<br> Click the dropdown to select suggested candidates:",
                unsafe_allow_html=True
            )


        # Dropdown for suggestion
        choice = st.selectbox(
            ''
            ,cand_option
            ,key=f'cand_{row['token_id']}'
        )

        # Apply correction button, skip if '(ignore)' selected
        with pos1:
            if st.button('Apply correction'):
                if choice !='(ignore)':
                    df.at[row.name, 'original_token'] = choice

                # Clear the error status
                df.at[row.name, 'error_type'] = 'none'
                st.session_state.processed_df = df
                st.rerun()

    else:
        st.success('Analysis completed. The text consists no spelling error.')

        final_text = ''.join(df['original_token'].fillna('').astype(str) + df['space'].fillna('').astype(str))

        # For download
        with pos2:
            st.download_button('Click here to download corrected text.', final_text, file_name='corrected_text.txt')

    # For start over
    with pos3:
        if st.button('Start over'):

            to_clear = ['text_input', 'processed_df']

            for key in to_clear:
                if key in st.session_state:
                    del st.session_state[key]
            
            st.session_state.page = 'input'
        
            st.rerun()
        
