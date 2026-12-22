from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# 1. Page Setup
st.set_page_config(page_title="CICIDS2017 Intrusion Detection", layout="wide")
st.title("Network Intrusion Detection App")
st.write("A dashboard to explore CICIDS2017 data, run EDA, train models, and predict cyber attacks.")

UNIVARIATE_NOTES_TEXT = """1. Destination port - Heavily right-skewed distribution dominated by low/well-known service ports, with a long tail extending into registered and ephemeral ports.

2. Right-skewed, two-peaked distribution across the traffic flows, where most connections are brief and a smaller second group stays open for a long time.

3. Subflow Fwd Bytes: Strongly right-skewed; most traffic carries tiny outgoing payloads or empty probes, while uploads, file transfers, and heavy bursts stretch a small share of flows much higher.

4. Fwd Packet Length Max: Strongly right-skewed; control packets, acknowledgments, and scans usually stay small, while occasional oversized outgoing packets pull the upper end far out.

5. Fwd Packet Length Mean: Strongly right-skewed; follows the same outgoing baseline of short headers and small messages, with sustained heavy streams dragging the tail upward.

6. Init_Win_bytes_backward: Strongly right-skewed; many flows have little or no return window information, while servers set up with large buffers—such as during web attacks—form a high-end cluster.

7. Init_Win_bytes_forward: Moderately right-skewed; typical client setups stay on the lower side, while newer stacks and automated tools often advertise much larger windows.

8. Flow IAT Max: Moderately right-skewed; routine requests, lookups, and quick scans leave short gaps, whereas idle waits, slow holds, and flooding sessions stay open for much longer stretches.

9. Packet Length Mean: Mildly to moderately right-skewed; anchored by small back-and-forth exchanges, with a second grouping and upper tail driven by heavy responses and floods.

10. Bwd Packet Length Mean: Mildly right-skewed; many connections see minimal or missing server replies, while large flood responses create a noticeable second group far above the baseline."""

BIVARIATE_NOTES_TEXT = """num_cont

Flow Duration: DoS connections last by far the longest on average, DDoS and Normal Traffic are moderate, and Bots and Port Scanning are very brief.   

Flow Bytes/s: Normal Traffic moves data much faster per second than any attack type, with Bots and Port Scanning a distant second and Web Attacks near zero.   

Flow Packets/s: Port Scanning has the highest overall packet rate, followed by Normal Traffic and Bots, while DDoS is very low.  

Fwd Packets/s: Normal Traffic sends outgoing packets fastest, with Port Scanning and Bots also high and DDoS near zero.   

Bwd Packets/s: Port Scanning and Bots have the highest return packet rates, while DoS and DDoS are near zero.   

Total Length of Fwd Packets: Bots send the largest total outgoing byte volume (with wide variation), followed by Web Attacks, while DDoS and Port Scanning are near zero.   

Fwd Packet Length Max: Bots, DoS, Normal Traffic, and Brute Force reach the highest peak outgoing packet sizes; DDoS and Port Scanning stay very small.   

Fwd Packet Length Min: Normal Traffic has the highest minimum outgoing packet size, while all attack types sit near zero.  

Fwd Packet Length Mean: Bots have the highest average outgoing packet size (with wide spread), followed by Normal Traffic and DoS, while Port Scanning is tiny.  

Fwd Packet Length Std: Bots and DoS show the biggest swings in outgoing packet sizes, while DDoS and Port Scanning barely vary. 

Subflow Fwd Bytes: Bots send the largest outgoing subflow byte volume (with wide spread), followed by Web Attacks, while DDoS and Port Scanning are near zero.   

Bwd Packet Length Max: DoS and DDoS reach the biggest incoming peak packet sizes, far above Normal Traffic and all other attacks.   

Bwd Packet Length Min: Normal Traffic has the highest minimum incoming packet size, while attack types sit very low or near zero.   

Bwd Packet Length Mean: DoS and DDoS have much higher average incoming packet sizes than Normal Traffic and the remaining attacks.   

Bwd Packet Length Std: DoS and DDoS show the widest swings in incoming packet sizes, while Port Scanning is near zero.   

Min Packet Length: Normal Traffic has the highest minimum packet size overall, while attack categories stay very small.  

Max Packet Length: DoS and DDoS hit the highest overall peak packet sizes, while Port Scanning is near zero.  

Packet Length Mean: DoS and DDoS average much larger packets than Normal Traffic, with Port Scanning the smallest.   

Packet Length Std: DoS and DDoS have the highest spread in packet sizes across a flow.  

Packet Length Variance: DDoS has the highest packet-size variance, followed by DoS, while most other categories sit very low.

Average Packet Size: DDoS and DoS have much larger average packets than Normal Traffic, while Port Scanning is tiny.   

Fwd Header Length: Normal Traffic drops sharply below zero with wide spread, while all attack categories stay close to zero.   

Bwd Header Length: Normal Traffic again drops heavily into negative values with wide spread, while attack types sit near or slightly above zero.   

Flow IAT Mean: DoS has the longest average gaps between packets, followed by DDoS and Web Attacks, while Bots and Port Scanning are very tight.   

Flow IAT Std: DoS shows by far the biggest swings in packet spacing, with DDoS a distant second.   

Flow IAT Max: DoS reaches the longest single pause between packets, followed by DDoS, while Bots and Port Scanning are near zero.   

Flow IAT Min: DoS has the highest minimum gap between packets, Normal Traffic is moderate, and the other attacks are near zero.   

Fwd IAT Total: DoS accumulates the largest total outgoing gap time, followed by DDoS, while Bots and Port Scanning are near zero.   

Fwd IAT Mean: DoS has much longer average outgoing gaps than every other category, with DDoS and Web Attacks far behind.   

Fwd IAT Std: DoS shows the widest variation in outgoing packet spacing, followed by DDoS, while Bots and Port Scanning barely move.  

Fwd IAT Max: DoS has the longest maximum pause between outgoing packets, followed by DDoS, while Bots and Port Scanning are very short.  

Fwd IAT Min: DoS and Normal Traffic have the largest minimum gaps between outgoing packets, while DDoS, Brute Force, and Web Attacks are near zero.   

Bwd IAT Total: DoS accumulates the most total incoming pause time, followed by Normal Traffic and Brute Force, while Bots, DDoS, and Port Scanning stay near zero.   

Bwd IAT Mean: DoS has by far the highest average gap between incoming packets, Normal Traffic is moderate, and the other categories are low.   

Bwd IAT Std: DoS shows the biggest swings in incoming packet timing, with Normal Traffic and Brute Force much smaller.   

Bwd IAT Max: DoS hits the highest peak gap between incoming packets, far above Normal Traffic and Brute Force.   

Bwd IAT Min: Normal Traffic and DoS have the highest minimum gaps between incoming packets, while DDoS, Brute Force, and Web Attacks are near zero.

Initial forward window (Init_Win_bytes_forward): Web Attacks and Brute Force start with much larger outgoing window sizes, followed by Port Scanning, while DoS, Bots, and DDoS are comparatively small.   

Initial backward window (Init_Win_bytes_backward): Web Attacks stand out dramatically with a huge return window size, while Normal Traffic is modest and all other categories are near zero.   

Active Mean: DDoS has the longest average active bursts, followed by DoS and Normal Traffic, while Bots, Port Scanning, Brute Force, and Web Attacks sit near zero.   

Active Max: DDoS, DoS, and Normal Traffic all reach high peak active durations, whereas the other four attack types stay near zero.   

Active Min: DDoS has by far the highest minimum active burst, followed by DoS and Normal Traffic, while the remaining types are near zero.   

Idle Mean: DoS stays idle for the longest stretches on average, with DDoS a distant second and Normal Traffic much lower.   

Idle Max: DoS hits the highest peak idle time by a wide margin, followed by DDoS and Normal Traffic, while the others are near zero.   

Bivariate analysis_ Num-dis

Destination Port: Bots use much higher port numbers on average than other traffic, followed by Normal Traffic and Port Scanning, while DoS, DDoS, Brute Force, and Web Attacks stay near zero.   Total Fwd Packets: Normal Traffic sends the most outgoing packets on average (with wide variation), Brute Force and Web Attacks are moderate, and Port Scanning sends the fewest.   FIN Flag Count: DoS stands out with a noticeably higher average FIN flag count, while Normal Traffic is tiny and the other attack types are close to zero.   PSH Flag Count: Port Scanning and Web Attacks push data almost every time, Brute Force and Bots are fairly high, and DoS is the lowest.   ACK Flag Count: DDoS and DoS show the strongest average ACK flag activity, while Port Scanning is near zero.   Active forward data packets (act_data_pkt_fwd): Normal Traffic has the highest average with wide spread, Brute Force is also high, and Port Scanning is near zero.   Minimum forward segment size (min_seg_size_forward): Only Normal Traffic drops heavily into negative values with wide spread, while every attack category sits near zero."""

MULTIVARIATE_NOTES_TEXT = """- **DoS:** Long, quiet connections with big packets and lots of idle gaps.
- **DDoS:** Big packets and steady active bursts, without the long idle pauses of DoS.
- **Normal Traffic:** Heavy overall data flow and lots of packets moving through.
- **Port Scanning:** Quick, short bursts of tiny probes.
- **Bots:** Short, fairly fast flows with relatively few outgoing packets.
- **Brute Force & Web Attacks:** Look very similar to each other on these basic flow metrics."""

REPORT_PATH = Path("artifacts/eda_report.html")


def build_eda_html(data: pd.DataFrame, summaries: dict[str, str] | None = None) -> str:
    summaries = summaries or {}
    summary_html = data.describe(include="all").to_html()
    uni_html = summaries.get("univariate", "").replace("\n", "<br>")
    bi_html = summaries.get("bivariate", "").replace("\n", "<br>")
    multi_html = summaries.get("multivariate", "").replace("\n", "<br>")
    return f"""
    <html>
      <head>
        <meta charset="utf-8">
        <title>CICIDS2017 EDA Report</title>
        <style>
          body {{ font-family: Arial, sans-serif; margin: 24px; line-height: 1.5; }}
          table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
          th, td {{ border: 1px solid #ddd; padding: 6px; text-align: left; }}
        </style>
      </head>
      <body>
        <h1>CICIDS2017 EDA Report</h1>
        <h2>Univariate Analysis Summary</h2>
        <p>{uni_html}</p>
        <h2>Bivariate Analysis Summary</h2>
        <p>{bi_html}</p>
        <h2>Multivariate Analysis Summary</h2>
        <p>{multi_html}</p>
        <h2>Dataset Summary Statistics</h2>
        {summary_html}
      </body>
    </html>
    """


def render_eda_report_downloads(data: pd.DataFrame, summaries: dict[str, str], prefix: str) -> str:
    md_report = (
        "# EDA Analysis Summary\n\n"
        "## Univariate Analysis Summary\n"
        f"{summaries.get('univariate', '')}\n\n"
        "## Bivariate Analysis Summary\n"
        f"{summaries.get('bivariate', '')}\n\n"
        "## Multivariate Analysis Summary\n"
        f"{summaries.get('multivariate', '')}\n"
    )
    html_content = build_eda_html(data, summaries)

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            "Download EDA Summary (.md)",
            data=md_report,
            file_name="eda_summary.md",
            mime="text/markdown",
            key=f"{prefix}_md_download",
        )
    with col_dl2:
        st.download_button(
            "Download EDA Report (.html)",
            data=html_content,
            file_name="eda_report.html",
            mime="text/html",
            key=f"{prefix}_html_download",
        )
    return html_content


# 2. Load and Clean Data (Cached so it loads fast)
@st.cache_data
def load_data():
    df = pd.read_csv(r"D:\pandas\.venv\Project_2\CICIDS2017_300K_Cleaned.csv")
    return df


# Load the dataset
try:
    df = load_data()
except FileNotFoundError:
    st.error("CSV file not found! Please make sure the CSV file is in the same folder as app.py.")
    st.stop()


# 3. Sidebar Menu
menu = st.sidebar.radio(
    "Choose a Section",
    ["Data Overview", "EDA Analysis", "Train Model & Evaluate", "Predict Traffic"],
)

# --- SECTION 1: DATA OVERVIEW ---
if menu == "Data Overview":
    st.subheader("Dataset Preview")
    st.dataframe(df.head(20), use_container_width=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Rows", f"{df.shape[0]:,}")
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Attack Classes", df["Attack Type"].nunique())

    st.subheader("Attack Type Distribution")
    st.bar_chart(df["Attack Type"].value_counts())


# --- SECTION 2: EDA ANALYSIS ---
elif menu == "EDA Analysis":
    st.subheader("Exploratory Data Analysis (EDA)")

    eda_type = st.selectbox(
        "Select EDA Analysis Type",
        ["Univariate Analysis", "Bivariate Analysis", "Multivariate Analysis"],
    )

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # --- 2A. UNIVARIATE ANALYSIS ---
    if eda_type == "Univariate Analysis":
        st.markdown("#### Univariate Data Visualization")
        mode = st.radio("Variable Type", ["Numeric", "Categorical"], horizontal=True, key="eda_uni_mode")

        if mode == "Numeric":
            col = st.selectbox("Select numeric feature", num_cols, key="eda_uni_num_col")
            bins = st.slider("Histogram bins", 10, 100, 30, key="eda_uni_bins")
            use_log = st.checkbox("Apply log1p scale (for skewed features)", value=False, key="eda_uni_log")

            series = df[col].dropna()
            plot_series = np.log1p(series.clip(lower=0)) if use_log else series

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mean", f"{series.mean():.2f}")
            c2.metric("Median", f"{series.median():.2f}")
            c3.metric("Std Dev", f"{series.std():.2f}")
            c4.metric("Skewness", f"{series.skew():.2f}")

            fig, ax = plt.subplots(figsize=(9, 5))
            ax.hist(plot_series, bins=bins, edgecolor="black", alpha=0.8)
            ax.set_xlabel(f"{col} (log1p)" if use_log else col)
            ax.set_ylabel("Count")
            ax.set_title(f"Distribution of {col}" + (" (log1p)" if use_log else ""))
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        else:
            cat_cols = [c for c in df.select_dtypes(exclude=[np.number]).columns]
            col = st.selectbox("Select categorical feature", cat_cols, key="eda_uni_cat_col")
            top_cats = df[col].astype(str).value_counts().head(20).index.tolist()
            plot_df = df[df[col].astype(str).isin(top_cats)].copy()
            plot_df[col] = plot_df[col].astype(str)

            fig, ax = plt.subplots(figsize=(10, 5))
            sns.countplot(data=plot_df, x=col, order=top_cats, ax=ax)
            ax.set_title(f"Countplot of {col}")
            plt.xticks(rotation=25, ha="right")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    # --- 2B. BIVARIATE ANALYSIS ---
    elif eda_type == "Bivariate Analysis":
        st.markdown("#### Bivariate Analysis (Numerical vs. Categorical)")
        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        if not num_cols or not cat_cols:
            st.info("Need at least one numerical and one categorical column for bivariate analysis.")
        else:
            c1, c2 = st.columns(2)
            num_col = c1.selectbox("Numerical feature", num_cols, key="eda_bi_num_col")
            default_cat_idx = cat_cols.index("Attack Type") if "Attack Type" in cat_cols else 0
            cat_col = c2.selectbox("Categorical feature", cat_cols, index=default_cat_idx, key="eda_bi_cat_col")

            use_log = st.checkbox("Apply log1p scale to numerical feature", value=True, key="eda_bi_num_cat_log")

            categories = df[cat_col].astype(str).value_counts().head(15).index.tolist()
            plot_df = df[df[cat_col].astype(str).isin(categories)][[cat_col, num_col]].copy()
            plot_df[cat_col] = plot_df[cat_col].astype(str)
            if use_log:
                plot_df[num_col] = np.log1p(plot_df[num_col].clip(lower=0))

            fig, ax = plt.subplots(figsize=(10, 5))
            sns.barplot(data=plot_df, x=cat_col, y=num_col, order=categories, ax=ax)
            ax.set_ylabel(f"{num_col} (log1p)" if use_log else num_col)
            ax.set_xlabel(cat_col)
            ax.set_title(f"{num_col} by {cat_col}")
            plt.xticks(rotation=25, ha="right")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    # --- 2C. MULTIVARIATE ANALYSIS ---
    else:
        st.markdown("### Multivariate Analysis")

        default_profile_cols = [
            "Flow Duration",
            "Total Fwd Packets",
            "Flow Bytes/s",
            "Flow Packets/s",
            "Packet Length Mean",
            "Active Mean",
            "Idle Mean",
        ]
        available_defaults = [c for c in default_profile_cols if c in df.columns]
        profile_cols = st.multiselect(
            "Select Features for Attack Profile",
            options=num_cols,
            default=available_defaults if available_defaults else num_cols[:7],
        )

        if profile_cols:
            group_means = df.groupby("Attack Type")[profile_cols].mean()
            group_std = group_means.std().replace(0, np.nan)
            group_z = (group_means - group_means.mean()) / group_std

            fig, ax = plt.subplots(figsize=(10, 5))
            sns.heatmap(group_z, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax)
            ax.set_title("Multivariate Attack Profile")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            with st.expander("Group Means Table"):
                st.dataframe(group_means.round(2), use_container_width=True)
        else:
            st.info("Select at least one numeric feature to generate the multivariate profile.")

        st.markdown("### Multivariate Analysis Summary")
        st.session_state["eda_summaries"]["multivariate"] = st.text_area(
            "Write your Multivariate Analysis summary here:",
            value=st.session_state["eda_summaries"]["multivariate"],
            height=140,
            placeholder="e.g., Summarize distinct z-score signatures across DDoS, DoS, Port Scanning, Brute Force, Web Attacks, Bots, and Normal Traffic...",
        )

    # Consolidated summary export
        eda_summaries = st.session_state.setdefault(
          "eda_summaries",
           {
             "univariate": UNIVARIATE_NOTES_TEXT,
             "bivariate": BIVARIATE_NOTES_TEXT,
             "multivariate": MULTIVARIATE_NOTES_TEXT,
            },
)
        html_content = render_eda_report_downloads(df, eda_summaries, "overview")
        with st.expander("EDA Report & Downloads", expanded=False):
            html_content = render_eda_report_downloads(df, st.session_state["eda_summaries"], "overview")
            st.components.v1.html(html_content, height=450, scrolling=True)

# --- SECTION 3: TRAIN MODEL & EVALUATE ---
elif menu == "Train Model & Evaluate":
    st.subheader("Train Decision Tree Classifier")

    sample_size = st.slider(
        "Select sample size for training (smaller = faster)",
        10000,
        min(100000, len(df)),
        min(30000, len(df)),
        step=10000,
    )

    top_features = [
        "Subflow Fwd Bytes", "Fwd Packet Length Mean", "Fwd Packet Length Max",
        "Flow IAT Max", "Init_Win_bytes_backward", "Destination Port",
        "Flow Duration", "Fwd IAT Max",
    ]
    missing_feats = [c for c in top_features if c not in df.columns]
    if missing_feats:
        st.error(f"Missing expected feature columns: {missing_feats}")
        st.stop()

    if st.button("Train Model"):
        with st.spinner("Training model..."):
            df_sample = df.sample(n=sample_size, random_state=42)

            X = df_sample[top_features]
            y_raw = df_sample["Attack Type"].astype(str)
            le = LabelEncoder()
            y = le.fit_transform(y_raw)

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            model = DecisionTreeClassifier(max_depth=5, random_state=42)
            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            class_names = list(le.classes_)

            dt_model_pipeline = {"model": model, "label_encoder": le}
            x_test_new = X_test.copy()
            explainer = shap.TreeExplainer(dt_model_pipeline["model"], x_test_new)
            dt_shap = explainer(x_test_new)

            st.session_state["model"] = model
            st.session_state["dt_model_pipeline"] = dt_model_pipeline
            st.session_state["label_encoder"] = le
            st.session_state["features"] = top_features
            st.session_state["x_test_new"] = x_test_new
            st.session_state["dt_shap"] = dt_shap
            st.session_state["eval"] = {
                "model_name": "Decision Tree",
                "acc": acc,
                "y_test": y_test,
                "y_pred": np.asarray(y_pred),
                "class_names": class_names,
            }

        st.success(f"Model Trained! Accuracy: **{acc * 100:.2f}%**")

    if "eval" in st.session_state:
        ev = st.session_state["eval"]
        class_names = ev["class_names"]
        y_true = ev["y_test"]
        y_pred = ev["y_pred"]

        st.metric("Test Accuracy", f"{ev['acc'] * 100:.2f}%")

        st.subheader("Confusion Matrix")
        normalize_mode = st.radio(
            "Matrix Display",
            ["Counts", "Row % (Recall)", "Count & Row %"],
            horizontal=True,
        )

        cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_pct = np.divide(
            cm * 100.0,
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        )

        cm_counts_df = pd.DataFrame(
            cm,
            index=[f"Actual: {c}" for c in class_names],
            columns=[f"Pred: {c}" for c in class_names],
        )
        cm_pct_df = pd.DataFrame(
            np.round(cm_pct, 2),
            index=[f"Actual: {c}" for c in class_names],
            columns=[f"Pred: {c}" for c in class_names],
        )
        cm_combined_df = pd.DataFrame(
            [
                [f"{cm[i, j]} ({cm_pct[i, j]:.1f}%)" for j in range(len(class_names))]
                for i in range(len(class_names))
            ],
            index=[f"Actual: {c}" for c in class_names],
            columns=[f"Pred: {c}" for c in class_names],
        )

        fig, ax = plt.subplots(figsize=(9, 7))
        if normalize_mode == "Row % (Recall)":
            disp = ConfusionMatrixDisplay(
                confusion_matrix=np.round(cm_pct, 1), display_labels=class_names
            )
            disp.plot(cmap="Blues", ax=ax, xticks_rotation=45, values_format=".1f")
        else:
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
            disp.plot(cmap="Blues", ax=ax, xticks_rotation=45, values_format="d")

        ax.set_title(f"{ev['model_name']} Confusion Matrix ({normalize_mode})")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        if normalize_mode == "Counts":
            st.dataframe(cm_counts_df, use_container_width=True)
        elif normalize_mode == "Row % (Recall)":
            st.dataframe(cm_pct_df, use_container_width=True)
        else:
            st.dataframe(cm_combined_df, use_container_width=True)

        with st.expander("Classification Report"):
            report_df = pd.DataFrame(
                classification_report(
                    y_true,
                    y_pred,
                    labels=np.arange(len(class_names)),
                    target_names=class_names,
                    output_dict=True,
                    zero_division=0,
                )
            ).transpose()
            st.dataframe(report_df.round(4), use_container_width=True)

        # SHAP Output
        if "dt_shap" in st.session_state and "x_test_new" in st.session_state:
          st.subheader("SHAP Beeswarm Plot")
          dt_shap = st.session_state["dt_shap"]
          x_test_new = st.session_state["x_test_new"]
          

          vals = np.asarray(dt_shap.values)
          base_vals = np.asarray(dt_shap.base_values)

        if vals.ndim == 3:
          class_idx = st.selectbox("Select Class", range(vals.shape[2]), key="shap_class_idx")
          exp = shap.Explanation(
             values=vals[:, :, class_idx],
             base_values=base_vals[:, class_idx] if base_vals.ndim == 2 else base_vals,
             data=x_test_new.to_numpy(),
             feature_names=list(x_test_new.columns),
         )
        else:
          exp = dt_shap

        plt.figure(figsize=(10, 5))
        shap.plots.beeswarm(exp, show=False)
        fig_shap = plt.gcf()
        plt.tight_layout()
        st.pyplot(fig_shap, use_container_width=True)
        plt.close(fig_shap)

        st.subheader("SHAP Waterfall Plot")
        row_idx = st.slider(
        "Select Test Sample",
        min_value=0,
        max_value=max(len(x_test_new) - 1, 0),
        value=0,
        key="shap_waterfall_row",
    )

    plt.figure(figsize=(10, 5))
    shap.plots.waterfall(exp[row_idx], show=False)
    fig_wf = plt.gcf()
    plt.tight_layout()
    st.pyplot(fig_wf, use_container_width=True)
    plt.close(fig_wf)

# --- SECTION 4: PREDICT ---
elif menu == "Predict Traffic":
    st.subheader("Predict Attack Type")

    if "model" not in st.session_state:
        st.warning("Please go to **Train Model & Evaluate** and click **Train Model** first.")
    else:
        st.write("Enter network traffic values below to classify it:")

        features = st.session_state["features"]
        user_inputs = {}

        cols = st.columns(2)
        for i, feat in enumerate(features):
            default_val = float(df[feat].median())
            with cols[i % 2]:
                user_inputs[feat] = st.number_input(feat, value=default_val)

        if st.button("Predict"):
            model = st.session_state["model"]
            le = st.session_state.get("label_encoder")
            input_df = pd.DataFrame([user_inputs])

            pred_raw = model.predict(input_df)[0]
            probs = model.predict_proba(input_df)[0]

            if le is not None:
                classes = list(le.classes_)
                prediction = le.inverse_transform([int(pred_raw)])[0]
            else:
                classes = list(model.classes_)
                prediction = pred_raw

            normal_labels = {"normal traffic", "benign", "normal"}
            attack_prob = sum(
                p for cls, p in zip(classes, probs)
                if str(cls).strip().lower() not in normal_labels
            )
            risk_score = round(float(attack_prob) * 100, 1)

            if risk_score >= 80:
                severity = "Critical"
            elif risk_score >= 50:
                severity = "High"
            elif risk_score >= 20:
                severity = "Medium"
            else:
                severity = "Low"

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted Class", prediction)
            m2.metric("Risk Score", f"{risk_score} / 100")
            m3.metric("Severity", severity)

            st.progress(min(max(risk_score / 100.0, 0.0), 1.0))

            if str(prediction).strip().lower() in normal_labels and risk_score < 20:
                st.success(f"Traffic looks normal (Risk Score: {risk_score}/100).")
            else:
                st.error(f"Alert! Elevated risk detected — Predicted: **{prediction}** ({risk_score}/100).")

            prob_df = (
                pd.DataFrame({"Class": classes, "Probability (%)": np.round(probs * 100, 2)})
                .sort_values("Probability (%)", ascending=False)
                .reset_index(drop=True)
            )
            st.dataframe(prob_df, use_container_width=True)