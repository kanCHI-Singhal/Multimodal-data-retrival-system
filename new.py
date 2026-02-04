# AUTO SCROLL TO BOTTOM
scroll_js = """
<script>
    var chatBox = window.parent.document.querySelector('.block-container');
    chatBox.scrollTo({ top: chatBox.scrollHeight, behavior: 'smooth' });
</script>
"""
st.markdown(scroll_js, unsafe_allow_html=True)
