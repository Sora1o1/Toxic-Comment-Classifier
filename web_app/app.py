"""
Streamlit Web Application for Toxic Comment Classification.
Interactive interface for testing and exploring the model.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List

from src.models import BaselineClassifier
from src.explainability import ModelExplainer

# Page config
st.set_page_config(
    page_title="Toxic Comment Classifier",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .toxic-warning {
        background-color: #ffebee;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #f44336;
    }
    .safe-message {
        background-color: #e8f5e9;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)

# Constants
LABEL_NAMES = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
LABEL_DESCRIPTIONS = {
    "toxic": "🔴 General toxic or offensive language",
    "severe_toxic": "🔴🔴 Severely toxic or extremely offensive",
    "obscene": "🔞 Obscene or vulgar content",
    "threat": "⚠️ Threats or intimidation",
    "insult": "💢 Insulting or demeaning language",
    "identity_hate": "🚫 Hate speech based on identity (race, religion, etc.)",
}

# ========== Helper Functions ==========

@st.cache_resource
def load_model(model_type: str):
    """Load model with caching."""
    try:
        model_path = f"models_saved/{model_type}"
        
        with st.spinner(f"Loading {model_type} model..."):
            if model_type == "baseline":
                model = BaselineClassifier.load_model(model_path)
            elif model_type == "transformer":
                from src.models import TransformerClassifier

                model = TransformerClassifier.load_model(model_path)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
        
        st.success(f"✓ {model_type.capitalize()} model loaded!")
        return model
        
    except Exception as e:
        st.error(f"Error loading {model_type} model: {e}")
        st.info("Please ensure models are trained and saved in models_saved/ directory")
        return None


def predict_toxicity(model, text: str, threshold: float = 0.5) -> Dict:
    """Make prediction on text."""
    proba = model.predict_proba([text])[0]
    
    predictions = {label: float(proba[i]) for i, label in enumerate(LABEL_NAMES)}
    labels = {label: int(proba[i] >= threshold) for i, label in enumerate(LABEL_NAMES)}
    
    is_toxic = any(labels.values())
    max_score = float(max(predictions.values()))
    max_label = max(predictions, key=predictions.get)
    
    return {
        "predictions": predictions,
        "labels": labels,
        "is_toxic": is_toxic,
        "max_score": max_score,
        "max_label": max_label,
    }


def create_gauge_chart(score: float, label: str) -> go.Figure:
    """Create gauge chart for toxicity score."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': label.replace('_', ' ').title(), 'font': {'size': 20}},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': '#90EE90'},
                {'range': [30, 70], 'color': '#FFD700'},
                {'range': [70, 100], 'color': '#FF6347'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    
    return fig


def create_bar_chart(predictions: Dict, threshold: float = 0.5) -> go.Figure:
    """Create bar chart for all predictions."""
    df = pd.DataFrame([
        {"Label": label.replace('_', ' ').title(), "Score": score}
        for label, score in predictions.items()
    ])
    
    fig = px.bar(
        df,
        x="Label",
        y="Score",
        color="Score",
        color_continuous_scale=["green", "yellow", "red"],
        range_color=[0, 1],
        title="Toxicity Scores by Category",
    )
    
    fig.update_layout(
        height=400,
        xaxis_tickangle=-45,
        showlegend=False,
    )
    
    fig.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="Threshold")
    
    return fig


# ========== Main App ==========

def main():
    """Main application."""
    
    # Header
    st.markdown('<p class="main-header">🛡️ Toxic Comment Classifier</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">AI-powered tool to detect toxic, offensive, and harmful language</p>',
        unsafe_allow_html=True
    )
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        model_type = st.selectbox(
            "Select Model",
            ["transformer", "baseline"],
            help="Choose the model for classification",
        )
        
        threshold = st.slider(
            "Classification Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Probability threshold for binary classification",
        )
        
        show_explanation = st.checkbox(
            "Show Explanation",
            value=False,
            help="Display why the model made its prediction (may be slow)",
        )
        
        st.markdown("---")
        st.header("📊 About")
        st.info(
            """
            This application uses transformer and linear NLP models to detect various types 
            of toxic language in text, including:
            
            - General toxicity
            - Severe toxicity
            - Obscene language
            - Threats
            - Insults
            - Identity-based hate
            
            **Built with**: PyTorch, Transformers, Streamlit
            """
        )
        
        st.markdown("---")
        st.header("📚 Label Guide")
        for label, desc in LABEL_DESCRIPTIONS.items():
            st.markdown(f"**{desc}**")
    
    # Load model
    model = load_model(model_type)
    
    if model is None:
        st.error("⚠️ Model could not be loaded. Please check the error message above.")
        return
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Single Comment", "📝 Batch Analysis", "📖 Examples"])
    
    # Tab 1: Single Comment Analysis
    with tab1:
        st.header("Analyze a Single Comment")
        
        # Input
        user_input = st.text_area(
            "Enter comment to analyze:",
            value=st.session_state.get("example_input", ""),
            height=150,
            placeholder="Type or paste a comment here...",
            help="Enter any text to check for toxicity",
        )
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            analyze_button = st.button("🔍 Analyze", type="primary", use_container_width=True)
        
        with col2:
            clear_button = st.button("🗑️ Clear", use_container_width=True)
        
        if clear_button:
            st.rerun()
        
        if analyze_button and user_input.strip():
            with st.spinner("Analyzing..."):
                # Make prediction
                result = predict_toxicity(model, user_input, threshold=threshold)
                
                # Display result
                st.markdown("---")
                
                # Overall result
                if result["is_toxic"]:
                    st.markdown(
                        f'<div class="toxic-warning">'
                        f'<h3>⚠️ Potentially Toxic Content Detected</h3>'
                        f'<p>Primary category: <strong>{result["max_label"].replace("_", " ").title()}</strong> '
                        f'(confidence: {result["max_score"]*100:.1f}%)</p>'
                        f'</div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        '<div class="safe-message">'
                        '<h3>✅ No Toxic Content Detected</h3>'
                        '<p>This comment appears to be appropriate and non-toxic.</p>'
                        '</div>',
                        unsafe_allow_html=True
                    )
                
                # Detailed scores
                st.subheader("📊 Detailed Toxicity Scores")
                
                # Create gauge charts
                cols = st.columns(3)
                for idx, (label, score) in enumerate(result["predictions"].items()):
                    with cols[idx % 3]:
                        fig = create_gauge_chart(score, label)
                        st.plotly_chart(fig, use_container_width=True)
                
                # Bar chart
                st.plotly_chart(
                    create_bar_chart(result["predictions"], threshold=threshold),
                    use_container_width=True
                )
                
                # Binary labels
                st.subheader("🏷️ Binary Classification")
                label_cols = st.columns(len(LABEL_NAMES))
                for idx, (label, value) in enumerate(result["labels"].items()):
                    with label_cols[idx]:
                        if value == 1:
                            st.error(f"✗ {label.replace('_', ' ').title()}")
                        else:
                            st.success(f"✓ {label.replace('_', ' ').title()}")
                
                # Explanation
                if show_explanation:
                    st.subheader("💡 Why this prediction?")
                    with st.spinner("Generating explanation..."):
                        try:
                            explainer = ModelExplainer(model, LABEL_NAMES, method="lime")
                            explanations = explainer.explain_prediction(user_input, num_features=5)
                            
                            # Show explanation for detected toxic categories
                            for label, exp in explanations.items():
                                if result["labels"][label] == 1 and 'features' in exp:
                                    with st.expander(f"🔍 {label.replace('_', ' ').title()} Explanation"):
                                        st.write(f"**Prediction Score:** {exp['prediction']:.4f}")
                                        st.write("**Key Contributing Words:**")
                                        
                                        for word, weight in exp['features']:
                                            direction = "increases" if weight > 0 else "decreases"
                                            color = "red" if weight > 0 else "green"
                                            st.markdown(
                                                f"- `{word}` → {direction} toxicity "
                                                f"<span style='color:{color}'>({weight:+.4f})</span>",
                                                unsafe_allow_html=True
                                            )
                        except Exception as e:
                            st.warning(f"Could not generate explanation: {e}")
        
        elif analyze_button:
            st.warning("⚠️ Please enter some text to analyze.")
    
    # Tab 2: Batch Analysis
    with tab2:
        st.header("Batch Comment Analysis")
        st.info("Analyze multiple comments at once. Enter one comment per line.")
        
        batch_input = st.text_area(
            "Enter multiple comments (one per line):",
            height=200,
            placeholder="Comment 1\nComment 2\nComment 3...",
        )
        
        if st.button("🔍 Analyze Batch", type="primary"):
            if batch_input.strip():
                comments = [line.strip() for line in batch_input.split('\n') if line.strip()]
                
                if len(comments) > 50:
                    st.warning("⚠️ Limited to 50 comments. Processing first 50...")
                    comments = comments[:50]
                
                with st.spinner(f"Analyzing {len(comments)} comments..."):
                    results = []
                    
                    progress_bar = st.progress(0)
                    for idx, comment in enumerate(comments):
                        result = predict_toxicity(model, comment, threshold=threshold)
                        results.append({
                            "Comment": comment[:100] + "..." if len(comment) > 100 else comment,
                            "Is Toxic": "Yes" if result["is_toxic"] else "No",
                            "Max Category": result["max_label"].replace('_', ' ').title(),
                            "Max Score": f"{result['max_score']*100:.1f}%",
                            **{label.replace('_', ' ').title(): f"{result['predictions'][label]*100:.0f}%" 
                               for label in LABEL_NAMES}
                        })
                        progress_bar.progress((idx + 1) / len(comments))
                    
                    # Display results
                    df = pd.DataFrame(results)
                    
                    # Summary statistics
                    toxic_count = df["Is Toxic"].value_counts().get("Yes", 0)
                    toxic_pct = (toxic_count / len(df)) * 100
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total Comments", len(df))
                    col2.metric("Toxic Comments", toxic_count)
                    col3.metric("Toxicity Rate", f"{toxic_pct:.1f}%")
                    
                    st.markdown("---")
                    st.subheader("📋 Results Table")
                    st.dataframe(df, use_container_width=True, height=400)
                    
                    # Download button
                    csv = df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="toxicity_analysis.csv",
                        mime="text/csv",
                    )
            else:
                st.warning("⚠️ Please enter some comments to analyze.")
    
    # Tab 3: Examples
    with tab3:
        st.header("📖 Example Comments")
        st.write("Try these examples to see how the model works:")
        
        examples = {
            "Non-Toxic Examples": [
                "Thank you for your helpful contribution!",
                "I respectfully disagree with your point, but I see where you're coming from.",
                "This is a great article, very informative!",
            ],
            "Mildly Toxic Examples": [
                "This is stupid and makes no sense.",
                "You clearly don't know what you're talking about.",
                "This is the worst idea I've ever heard.",
            ],
            "Severely Toxic Examples": [
                "You're an absolute idiot and everyone knows it.",
                "I hope something terrible happens to you.",
                "People like you are the scum of the earth.",
            ],
        }
        
        for category, comment_list in examples.items():
            st.subheader(category)
            for idx, example in enumerate(comment_list):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.text(example)
                with col2:
                    if st.button(f"Try this", key=f"{category}_{idx}"):
                        st.session_state['example_input'] = example
                        st.info("Example loaded! Go to 'Single Comment' tab to analyze.")


if __name__ == "__main__":
    main()
