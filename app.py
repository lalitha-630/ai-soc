            if report is None:
                st.warning("Upload the ML findings PDF first.")
            else:
                try:
                    reader = PdfReader(io.BytesIO(report.getvalue()))
                    report_text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
                    if not report_text:
                        st.warning("No selectable text was found. Please upload a text-based PDF.")
                    else:
                        context = "Uploaded ML findings PDF:\n" + report_text[:12000]
                        if st.session_state.pcap_context:
                            context += "\n\nPCAP context:\n" + st.session_state.pcap_context
                        if st.session_state.ml_context:
                            context += "\n\nML findings:\n" + st.session_state.ml_context
                        with st.spinner("The AI analyst is reviewing the report..."):
                            st.session_state.ai_answer = explain_answer(
                                query=question.strip() or "Summarize the findings.",
                                base_answer=context,
                            )
                except Exception as exc:
                    st.error(f"Could not process PDF: {exc}")
    with right:
        st.markdown(
            """
            <div class="panel">
              <div class="section-kicker">Suggested investigation prompts</div>
              <h3>Questions to ask</h3>
              <p style="color:#b7cadd;font-size:14px;">• Which flows should be investigated first?</p>
              <p style="color:#b7cadd;font-size:14px;">• What traffic patterns appear unusual?</p>
              <p style="color:#b7cadd;font-size:14px;">• Explain the ML findings in simple terms.</p>
              <p style="color:#b7cadd;font-size:14px;">• What additional evidence should an analyst collect?</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if st.session_state.ai_answer:
        st.markdown("---")
        st.markdown('<div class="section-kicker">Analyst response</div>', unsafe_allow_html=True)
        if st.session_state.ai_answer.startswith("LLM_ERROR:"):
            st.error(st.session_state.ai_answer)
        else:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown(st.session_state.ai_answer)
            st.markdown('</div>', unsafe_allow_html=True)

