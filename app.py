"""
Customer Retention Risk — Streamlit application entry point.
"""

import streamlit as st


def main():
    st.set_page_config(
        page_title="Customer Retention Risk",
        page_icon="📊",
        layout="wide",
    )
    st.title("Customer Retention Risk Dashboard")
    st.write("Welcome! This application helps predict and analyse customer churn risk.")


if __name__ == "__main__":
    main()
