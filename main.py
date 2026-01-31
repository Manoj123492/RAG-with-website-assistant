import streamlit as st

from rag import process_urls, generate_answer

st.title("RAG based website assistant")


url1 = st.sidebar.text_input("URL-1")
url2 = st.sidebar.text_input("URL-2")
url3 = st.sidebar.text_input("URL-3")


placeholder = st.empty()

process_url_button = st.sidebar.button("Process URLs")

if process_url_button:
    urls = [url for url in (url1, url2, url3) if url!='']
    
    if len(urls) == 0:
        placeholder.text("Please enter at least one URL.")
    else:
        for status in process_urls(urls):
            placeholder.text(status)
query = placeholder.text_input("Enter your query:")

if query:
    try:
        answer, source = generate_answer(query)
        st.header("Answer:")
        st.write(answer)
        if source:
            st.subheader("Source:")
            for  source in source.split("\n"):
                st.write(source)
    except RuntimeError as e:
        placeholder.text("Please click on 'Process URLs' button first to process the URLs.")