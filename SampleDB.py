import streamlit as st
import pandas as pd
import numpy as np
import graphviz
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.agents import create_pandas_dataframe_agent

# --- Configuration & State Management ---
st.set_page_config(page_title="MQ Network Optimizer", layout="wide", page_icon="🕸️")
load_dotenv()

# Initialize Session State for Data persistence
if 'df' not in st.session_state:
    st.session_state.df = None
if 'optimization_log' not in st.session_state:
    st.session_state.optimization_log = []

# --- Sidebar: Settings & Control ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Secure API Key Handling
    api_key = st.text_input("Google API Key", type="password", help="Get this from Google AI Studio")
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    
    st.divider()
    
    # Model Parameters
    model_version = st.selectbox("Gemini Model", ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"])
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2)
    
    st.subheader("💾 Data Operations")
    if st.button("Generate Sample Data"):
        # Generate non-optimized mock dataset
        data = {
            'Source_QM': ['QM_LND_01', 'QM_LND_01', 'QM_NY_02', 'QM_TOK_03', 'QM_TOK_03', 'QM_MUM_04', 'QM_LND_01'],
            'Target_QM': ['QM_NY_02', 'QM_TOK_03', 'QM_MUM_04', 'QM_LND_01', 'QM_MUM_04', 'QM_NY_02', 'QM_MUM_04'],
            'Channel_Name': ['CH.LND.NY', 'CH.LND.TOK', 'CH.NY.MUM', 'CH.TOK.LND', 'CH.TOK.MUM', 'CH.MUM.NY', 'CH.LND.MUM.LEGACY'],
            'Channel_Type': ['SDR', 'SDR', 'CLUSSDR', 'SDR', 'CLUSSDR', 'RCVR', 'SDR'],
            'Latency_ms': [120, 45, 210, 180, 250, 190, 800],
            'Throughput_msg_sec': [50, 1200, 300, 40, 850, 300, 10],
            'Queue_Depth': [5000, 120, 8900, 45, 230, 7800, 15000],
            'Status': ['Running', 'Running', 'Retrying', 'Running', 'Running', 'Stopped', 'Running']
        }
        st.session_state.df = pd.DataFrame(data)
        st.success("Sample dataset loaded!")

    # Export
    if st.session_state.df is not None:
        csv = st.session_state.df.to_csv(index=False).encode('utf-8')
        st.download_button("Download Topology CSV", csv, "mq_topology.csv", "text/csv")

# --- Core Logic Functions ---
def render_topology(df):
    """Generates a Graphviz Directed Graph from the DataFrame."""
    graph = graphviz.Digraph()
    graph.attr(rankdir='LR', bgcolor='transparent')
    graph.attr('node', shape='box', style='filled', fillcolor='#f0f2f6', fontname="Helvetica")
    graph.attr('edge', fontname="Helvetica", fontsize="10")

    for index, row in df.iterrows():
        # Color code nodes based on throughput logic (visual cue)
        graph.node(row['Source_QM'])
        graph.node(row['Target_QM'])
        
        # Edge styling based on metrics
        edge_color = "red" if row['Latency_ms'] > 200 or row['Status'] != 'Running' else "green"
        edge_style = "dashed" if row['Status'] != 'Running' else "solid"
        label = f"{row['Channel_Name']}\n{row['Latency_ms']}ms"
        
        graph.edge(row['Source_QM'], row['Target_QM'], label=label, color=edge_color, style=edge_style)
    
    return graph

def optimize_network(df):
    """Mock Optimization Engine: Identifies bottlenecks."""
    recommendations = []
    optimized_df = df.copy()
    
    # Rule 1: High Latency Check
    high_latency = optimized_df[optimized_df['Latency_ms'] > 200]
    if not high_latency.empty:
        for idx, row in high_latency.iterrows():
            recommendations.append(f"⚠️ High Latency detected on {row['Channel_Name']} ({row['Latency_ms']}ms). Recommendation: Enable compression or check route hops.")

    # Rule 2: Queue Depth Warning
    depth_issue = optimized_df[optimized_df['Queue_Depth'] > 5000]
    if not depth_issue.empty:
        for idx, row in depth_issue.iterrows():
            recommendations.append(f"🔥 Critical Queue Depth on {row['Channel_Name']}. Recommendation: Increase cluster receiver instances.")

    return recommendations

# --- Main UI Layout ---
st.title("📡 IBM MQ Network Optimizer")

if st.session_state.df is None:
    st.info("👋 Welcome! Please upload a CSV file or generate sample data from the sidebar to begin.")
    uploaded_file = st.file_uploader("Upload MQ Configuration CSV", type=['csv'])
    if uploaded_file:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.rerun()
else:
    # Tabs for Separation of Concerns
    tab1, tab2, tab3 = st.tabs(["📊 Data Overview", "🕸️ Topology Visualization", "🤖 AI Assistant"])

    with tab1:
        st.subheader("Current Network Metrics")
        
        # KPI Row
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Channels", len(st.session_state.df))
        col2.metric("Avg Latency", f"{int(st.session_state.df['Latency_ms'].mean())} ms")
        col3.metric("Critical Queues", len(st.session_state.df[st.session_state.df['Queue_Depth'] > 5000]))
        col4.metric("Stopped Channels", len(st.session_state.df[st.session_state.df['Status'] == 'Stopped']))
        
        st.dataframe(st.session_state.df, use_container_width=True)
        
        st.subheader("Optimization Engine Recommendations")
        recs = optimize_network(st.session_state.df)
        if recs:
            for r in recs:
                st.warning(r)
        else:
            st.success("✅ No critical bottlenecks detected.")

    with tab2:
        st.subheader("Network Topology Map")
        col_graph, col_legend = st.columns([3, 1])
        
        with col_graph:
            topology = render_topology(st.session_state.df)
            st.graphviz_chart(topology, use_container_width=True)
        
        with col_legend:
            st.markdown("""
            **Legend:**
            - 🟢 **Green Edge:** Healthy (<200ms)
            - 🔴 **Red Edge:** Critical/High Latency
            - ✂️ **Dashed:** Channel Stopped
            """)

    with tab3:
        st.subheader("Agentic Data Interrogation")
        st.markdown("Ask questions about your MQ infrastructure (e.g., *'Which channel has the highest latency?'* or *'Suggest a route to bypass QM_NY_02'*).")
        
        if not os.environ.get("GOOGLE_API_KEY"):
            st.error("⚠️ Please enter your Google API Key in the sidebar to enable the AI Agent.")
        else:
            # Chat Interface
            if "messages" not in st.session_state:
                st.session_state.messages = [{"role": "assistant", "content": "I have analyzed the topology. How can I help optimize your MQ network?"}]

            for msg in st.session_state.messages:
                st.chat_message(msg["role"]).write(msg["content"])

            if prompt := st.chat_input():
                st.session_state.messages.append({"role": "user", "content": prompt})
                st.chat_message("user").write(prompt)
                
                # LangChain Agent Initialization
                try:
                    llm = ChatGoogleGenerativeAI(model=model_version, temperature=temperature)
                    agent = create_pandas_dataframe_agent(
                        llm, 
                        st.session_state.df, 
                        verbose=True,
                        allow_dangerous_code=True # Required for experimental agent execution
                    )
                    
                    with st.spinner("Analyzing topology..."):
                        response = agent.invoke(prompt)
                        output_text = response['output']
                    
                    st.session_state.messages.append({"role": "assistant", "content": output_text})
                    st.chat_message("assistant").write(output_text)
                
                except Exception as e:
                    st.error(f"Agent Error: {str(e)}")
