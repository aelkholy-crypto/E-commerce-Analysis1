import io
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# إعداد الصفحة الرئيسية للتطبيق
st.set_page_config(
    page_title="Online Retail RFM Segmentation Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# قاموس الترجمة ثنائي اللغة (عربي / إنجليزي)
UI_TEXT = {
    "ar": {
        "lang_label": "اللغة / Language",
        "dir": "rtl",
        "eyebrow": "منصة تحليل وتقسيم العملاء · هندسة البيانات وتعلم الآلة",
        "title": "منصة تحليل وتقسيم عملاء Online Retail بتقنية RFM",
        "subtitle": "منظومة متكاملة لتنظيف البيانات وحساب RFM والتوحيد القياسي ومقارنة النماذج وبناء الخطط التسويقية",
        "sidebar_settings": "لوحة التحكم والإعدادات",
        "sidebar_hint": "اضبط المعاملات أو ارفع ملف البيانات لتحديث التحليلات والنماذج والرسوم لحظياً.",
        "upload_label": "رفع ملف Online Retail (.xlsx أو .csv) — اختياري",
        "upload_help": "إذا لم يتم رفع ملف، سيتم استخدام مجموعة بيانات محاكاة مطابقة لتوزيع Online Retail لتجربة اللوحة فوراً.",
        "demo_banner": "يتم حالياً عرض بيانات محاكاة مطابقة لتوزيع Online Retail؛ ارفع ملف Online Retail.xlsx للحصول على الأرقام الفعلية الكاملة.",
        "real_banner": "تم تحميل مجموعة البيانات الفعلية ومعالجتها بنجاح.",
        "n_clusters": "عدد المجموعات (K) لـ K-Means",
        "test_size": "نسبة بيانات الاختبار (Test Size)",
        "dbscan_eps": "معامل DBSCAN (eps)",
        "dbscan_min": "الحد الأدنى للنقاط (min_samples)",
        "segment_filter": "تصفية حسب الشريحة التسويقية",
        "all_segments": "كل الشرائح",
        "tab_overview": "نظرة عامة وRFM",
        "tab_eda": "رسوم استكشاف وترابط الخصائص",
        "tab_models": "مقارنة النماذج (Train / Test)",
        "tab_marketing": "الشرائح والخطط التسويقية",
        "tab_export": "تصدير البيانات والتصنيف الفوري",
        "kpi_customers": "إجمالي العملاء",
        "kpi_revenue": "إجمالي الإيرادات",
        "kpi_recency": "متوسط الحداثة (Recency)",
        "kpi_freq": "متوسط التكرار (Frequency)",
        "kpi_sil": "جودة K-Means (Silhouette)",
        "kpi_sub_cust": "العملاء النشطون بعد التنظيف",
        "kpi_sub_rev": "صافي إيرادات المعاملات الصالحة",
        "kpi_sub_rec": "أيام منذ آخر عملية شراء",
        "kpi_sub_freq": "متوسط عدد الفواتير للعميل",
        "kpi_sub_sil": "تماسك وفصل المجموعات",
        "sec_tables": "جداول RFM والمقاييس الموحدة",
        "sec_tables_desc": "مقارنة مباشرة بين القيم الفعلية لـ RFM والقيم بعد التحويل اللوغاريتمي (Log1p) والتوحيد القياسي (StandardScaler).",
        "rfm_raw_title": "أول 10 صفوف من جدول RFM",
        "rfm_scaled_title": "أول 10 صفوف بعد Log1p و StandardScaler",
        "sec_k_eval": "تقييم عدد المجموعات وحصة الإيرادات",
        "sec_k_desc": "تحليل Inertia وSilhouette عبر قيم K المختلفة مع توضيح مساهمة كل مجموعة في إجمالي الإيرادات.",
        "elbow_title": "منحنى Elbow (Inertia / WCSS)",
        "sil_k_title": "درجة Silhouette حسب قيمة K",
        "rev_share_title": "حصة الإيرادات لكل مجموعة",
        "dist_title": "توزيعات Recency و Frequency و Monetary (بعد Log1p)",
        "dist_desc": "توضح التوزيعات اللوغاريتمية الفروق السلوكية بين الشرائح في الحداثة والتكرار والإنفاق.",
        "sec_corr": "مصفوفات الترابط والرؤية ثلاثية الأبعاد",
        "corr_tx_title": "مصفوفة الترابط لخصائص المعاملات",
        "corr_rfm_title": "مصفوفة الترابط لمقاييس RFM و Log-RFM",
        "scatter_3d_title": "رؤية ثلاثية الأبعاد لشرائح العملاء (Log-RFM)",
        "train_test_title": "مقارنة أداء النماذج في Train و Test",
        "train_test_desc": "قياس ثبات التجميع وتعميمه بين بيانات التدريب والاختبار عبر ثلاثة مؤشرات مكملة.",
        "best_model_title": "الترتيب الإجمالي للنماذج على بيانات الاختبار",
        "cls_metrics_title": "مقاييس التصنيف (Supervised Check على تسميات K-Means)",
        "cls_desc": "تقييم قابلية التنبؤ بشرائح K-Means باستخدام RandomForestClassifier على بيانات الاختبار.",
        "cm_title": "مصفوفة الالتباس (Confusion Matrix)",
        "mkt_table_title": "ملخص الشرائح التسويقية والخطط المقترحة",
        "mkt_desc": "توزيع العملاء والإيرادات لكل شريحة مع خطة العمل المقترحة لدعم اتخاذ القرار التسويقي.",
        "seg_champions": "Champions",
        "seg_loyal": "Loyal / At-Risk High Value",
        "seg_new": "New / Promising",
        "seg_hib": "Hibernating / Churn Risk",
        "act_champions": "إتاحة مبكرة VIP، مزايا ولاء حصرية، ومكافآت إحالة للعملاء الأكثر إنفاقاً وتكراراً.",
        "act_loyal": "حملات استعادة موجهة، ترشيحات منتجات مكملة (Cross-Sell)، وعروض إعادة شراء مشروطة.",
        "act_new": "سلسلة ترحيب ومتابعة، حزم منتجات (Bundles)، وحوافز لرفع عدد مرات الشراء.",
        "act_hib": "عروض موسمية منخفضة التكلفة وحملات استعادة انتقائية لتجنب إهدار الميزانية.",
        "export_title": "تصدير المخرجات والنماذج الجاهزة",
        "export_desc": "حمّل جدول العملاء المصنفين وملفي StandardScaler وK-Means لاستخدامهم مباشرة في الإنتاج أو التقارير.",
        "download_csv": "تحميل جدول العملاء المصنفين (CSV)",
        "download_scaler": "تحميل StandardScaler (.joblib)",
        "download_km": "تحميل نموذج K-Means (.joblib)",
        "predictor_title": "أداة التصنيف الفوري لعميل جديد",
        "predictor_desc": "أدخل قيم Recency وFrequency وMonetary لأي عميل لاختبار تصنيفه الفوري والخطة التسويقية المناسبة له.",
        "input_recency": "الحداثة (Recency بالأيام)",
        "input_freq": "التكرار (Frequency عدد الفواتير)",
        "input_mon": "الإنفاق الكلي (Monetary)",
        "predict_btn": "تصنيف العميل الآن",
        "pred_result": "الشريحة المتوقعة للعميل:",
        "pred_action": "الخطة التسويقية المقترحة:",
        "footer_note": "منصة تحليل RFM وتقسيم العملاء · تصميم وتنفيذ تفاعلي بـ Streamlit و Plotly",
    },
    "en": {
        "lang_label": "اللغة / Language",
        "dir": "ltr",
        "eyebrow": "CUSTOMER SEGMENTATION STUDIO · DATA SCIENCE & ML",
        "title": "Online Retail RFM Segmentation Studio",
        "subtitle": "End-to-end data cleaning, RFM engineering, scaling, train/test model benchmarking, and marketing playbooks",
        "sidebar_settings": "Control Panel & Settings",
        "sidebar_hint": "Tune hyperparameters or upload a dataset to update metrics, models, and charts in real time.",
        "upload_label": "Upload Online Retail (.xlsx or .csv) — Optional",
        "upload_help": "If no file is uploaded, a realistic simulated Online Retail dataset is used so you can explore every chart immediately.",
        "demo_banner": "Displaying a realistic simulated Online Retail dataset. Upload Online Retail.xlsx to run on the full dataset.",
        "real_banner": "Dataset loaded and preprocessed successfully.",
        "n_clusters": "K-Means Clusters (K)",
        "test_size": "Test Split Ratio",
        "dbscan_eps": "DBSCAN eps",
        "dbscan_min": "DBSCAN min_samples",
        "segment_filter": "Filter by Marketing Segment",
        "all_segments": "All Segments",
        "tab_overview": "Overview & RFM",
        "tab_eda": "EDA & Correlations",
        "tab_models": "Models (Train / Test)",
        "tab_marketing": "Segments & Playbooks",
        "tab_export": "Export & Live Scorer",
        "kpi_customers": "Total Customers",
        "kpi_revenue": "Total Revenue",
        "kpi_recency": "Avg Recency (Days)",
        "kpi_freq": "Avg Frequency",
        "kpi_sil": "K-Means Silhouette",
        "kpi_sub_cust": "Active customers after cleaning",
        "kpi_sub_rev": "Net valid transaction revenue",
        "kpi_sub_rec": "Days since last purchase",
        "kpi_sub_freq": "Average invoices per customer",
        "kpi_sub_sil": "Cluster cohesion & separation",
        "sec_tables": "RFM & Scaled Feature Tables",
        "sec_tables_desc": "Side-by-side inspection of raw RFM values and Log1p + StandardScaler transformed features.",
        "rfm_raw_title": "Top 10 Rows of RFM Table",
        "rfm_scaled_title": "Top 10 Rows after Log1p & StandardScaler",
        "sec_k_eval": "Cluster Selection & Revenue Concentration",
        "sec_k_desc": "Evaluate Inertia and Silhouette across K values alongside each cluster share of total revenue.",
        "elbow_title": "Elbow Curve (Inertia / WCSS)",
        "sil_k_title": "Silhouette Score by K",
        "rev_share_title": "Revenue Share by Cluster",
        "dist_title": "Log1p Distributions of Recency, Frequency & Monetary",
        "dist_desc": "Log-transformed distributions highlight behavioral separation across segments.",
        "sec_corr": "Feature Correlations & 3D Cluster Space",
        "corr_tx_title": "Transaction Features Correlation Matrix",
        "corr_rfm_title": "RFM & Log-RFM Correlation Matrix",
        "scatter_3d_title": "3D Cluster View (Log-RFM Space)",
        "train_test_title": "Train vs. Test Performance Across Models",
        "train_test_desc": "Compare clustering stability and generalization across Train and Test splits on three metrics.",
        "best_model_title": "Overall Test Ranking Across Models",
        "cls_metrics_title": "Classification Metrics (Supervised Check on K-Means Labels)",
        "cls_desc": "Evaluate segment predictability using a RandomForestClassifier on the held-out test set.",
        "cm_title": "Confusion Matrix",
        "mkt_table_title": "Marketing Segments & Action Playbook",
        "mkt_desc": "Customer and revenue breakdown per segment paired with actionable retention and growth plays.",
        "seg_champions": "Champions",
        "seg_loyal": "Loyal / At-Risk High Value",
        "seg_new": "New / Promising",
        "seg_hib": "Hibernating / Churn Risk",
        "act_champions": "VIP early access, exclusive loyalty perks, and referral rewards for top spenders.",
        "act_loyal": "Targeted win-back campaigns, cross-sell recommendations, and time-bound reorder incentives.",
        "act_new": "Onboarding sequence, product bundles, and repeat-purchase nudges to build habits.",
        "act_hib": "Low-cost seasonal promos and selective reactivation to protect marketing ROI.",
        "export_title": "Export Artifacts & Trained Models",
        "export_desc": "Download the segmented customer table, StandardScaler, and K-Means model for downstream use.",
        "download_csv": "Download Segmented Customers (CSV)",
        "download_scaler": "Download StandardScaler (.joblib)",
        "download_km": "Download K-Means Model (.joblib)",
        "predictor_title": "Live New Customer Scorer",
        "predictor_desc": "Enter Recency, Frequency, and Monetary values to score a customer and view the recommended play.",
        "input_recency": "Recency (Days since last order)",
        "input_freq": "Frequency (Number of invoices)",
        "input_mon": "Monetary (Total spend)",
        "predict_btn": "Predict Customer Segment",
        "pred_result": "Predicted Segment:",
        "pred_action": "Recommended Marketing Action:",
        "footer_note": "RFM Customer Segmentation Studio · Built with Streamlit & Plotly",
    },
}

# تنسيق بصري احترافي باللون الأسود مع تدرج الأزرق إلى الأحمر
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        .stApp {
            background:
                radial-gradient(circle at 12% 14%, rgba(37, 99, 235, 0.22), transparent 36%),
                radial-gradient(circle at 88% 18%, rgba(239, 68, 68, 0.20), transparent 38%),
                linear-gradient(145deg, #05070d 0%, #0a1120 52%, #170810 100%);
            color: #f8fafc;
            font-family: 'Plus Jakarta Sans', 'Cairo', sans-serif;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #070b14 0%, #0e1629 58%, #1a0912 100%);
            border-right: 1px solid rgba(96, 165, 250, 0.22);
        }
        .hero-card {
            background: linear-gradient(110deg, rgba(29, 78, 216, 0.22) 0%, rgba(15, 23, 42, 0.86) 52%, rgba(220, 38, 38, 0.22) 100%);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 18px;
            padding: 24px 28px;
            margin-bottom: 18px;
            box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45);
        }
        .hero-eyebrow {
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #7dd3fc;
            background: rgba(14, 165, 233, 0.14);
            border: 1px solid rgba(125, 211, 252, 0.28);
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 10px;
        }
        .hero-title {
            margin: 0;
            font-size: 1.75rem;
            font-weight: 800;
            line-height: 1.25;
            background: linear-gradient(90deg, #e0f2fe 0%, #93c5fd 42%, #fca5a5 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .hero-subtitle {
            margin: 8px 0 0 0;
            color: #cbd5e1;
            font-size: 0.98rem;
            line-height: 1.6;
        }
        .kpi-card {
            background: linear-gradient(160deg, rgba(15, 23, 42, 0.90) 0%, rgba(17, 24, 39, 0.78) 100%);
            border: 1px solid rgba(96, 165, 250, 0.24);
            border-top: 3px solid #38bdf8;
            border-radius: 14px;
            padding: 15px 16px;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.30);
            transition: transform 0.18s ease, border-color 0.18s ease;
        }
        .kpi-card.accent-red {
            border-top-color: #ef4444;
        }
        .kpi-card:hover {
            transform: translateY(-2px);
            border-color: rgba(248, 113, 113, 0.45);
        }
        .kpi-label {
            font-size: 0.80rem;
            color: #94a3b8;
            font-weight: 600;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 1.38rem;
            font-weight: 800;
            color: #f8fafc;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.74rem;
            color: #64748b;
            margin-top: 5px;
        }
        .section-head {
            margin-top: 8px;
            margin-bottom: 10px;
            padding-bottom: 6px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
        }
        .section-head h3 {
            margin: 0;
            font-size: 1.15rem;
            font-weight: 700;
            color: #f1f5f9;
        }
        .section-head p {
            margin: 4px 0 0 0;
            font-size: 0.86rem;
            color: #94a3b8;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(15, 23, 42, 0.65);
            padding: 6px;
            border-radius: 12px;
            border: 1px solid rgba(148, 163, 184, 0.16);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 9px;
            padding: 8px 16px;
            font-weight: 600;
            color: #cbd5e1;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, rgba(37, 99, 235, 0.45), rgba(220, 38, 38, 0.42)) !important;
            color: #ffffff !important;
        }
        .app-footer {
            margin-top: 32px;
            padding-top: 14px;
            border-top: 1px solid rgba(148, 163, 184, 0.16);
            text-align: center;
            color: #64748b;
            font-size: 0.82rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def section_header(title: str, subtitle: str = ""):
    sub_html = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f"""
        <div class="section-head">
            <h3>{title}</h3>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card_html(label: str, value: str, sub: str, accent_red: bool = False) -> str:
    cls = "kpi-card accent-red" if accent_red else "kpi-card"
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def make_simulated_transactions(n_customers: int = 4338, seed: int = 42) -> pd.DataFrame:
    """إنشاء بيانات معاملات تحاكي توزيع Online Retail عند عدم توفر ملف محلي."""
    rng = np.random.default_rng(seed)
    recency_days = np.clip(rng.exponential(scale=85, size=n_customers), 0, 372).astype(int)
    freq_vals = np.clip(rng.geometric(p=0.22, size=n_customers), 1, 80)
    mon_vals = np.clip(rng.lognormal(mean=6.5, sigma=1.35, size=n_customers), 10.0, 250000.0)

    base_snapshot = pd.Timestamp("2011-12-10 12:00:00")
    rows = []
    inv_counter = 536365

    for idx in range(n_customers):
        cust_id = 12346 + idx
        f_cnt = int(freq_vals[idx])
        total_m = float(mon_vals[idx])
        last_dt = base_snapshot - pd.Timedelta(days=int(recency_days[idx]) + 1)

        weights = rng.dirichlet(np.ones(f_cnt))
        for inv_i in range(f_cnt):
            inv_counter += 1
            spread_days = int(rng.integers(0, 180)) if inv_i < f_cnt - 1 else 0
            inv_dt = last_dt - pd.Timedelta(days=spread_days, hours=int(rng.integers(8, 19)))
            line_rev = max(total_m * float(weights[inv_i]), 1.0)
            unit_p = round(float(rng.uniform(1.25, 25.0)), 2)
            qty = max(int(round(line_rev / unit_p)), 1)
            country = "United Kingdom" if rng.random() < 0.88 else str(
                rng.choice(["Germany", "France", "EIRE", "Spain", "Netherlands"])
            )
            rows.append(
                {
                    "InvoiceNo": str(inv_counter),
                    "StockCode": f"SKU{int(rng.integers(100, 999))}",
                    "Description": "Retail Item",
                    "Quantity": qty,
                    "InvoiceDate": inv_dt,
                    "UnitPrice": unit_p,
                    "CustomerID": float(cust_id),
                    "Country": country,
                }
            )

    df_sim = pd.DataFrame(rows)
    cancel_sample = df_sim.sample(n=min(120, len(df_sim)), random_state=seed).copy()
    cancel_sample["InvoiceNo"] = "C" + cancel_sample["InvoiceNo"]
    cancel_sample["Quantity"] = -cancel_sample["Quantity"]

    dup_sample = df_sim.sample(n=min(80, len(df_sim)), random_state=seed + 1).copy()
    return pd.concat([df_sim, cancel_sample, dup_sample], ignore_index=True)


@st.cache_data(show_spinner=False)
def load_raw_data(uploaded_bytes: bytes | None, file_name: str | None) -> tuple[pd.DataFrame, bool]:
    if uploaded_bytes is not None and file_name is not None:
        buf = io.BytesIO(uploaded_bytes)
        if file_name.lower().endswith(".csv"):
            return pd.read_csv(buf), False
        xls = pd.ExcelFile(buf)
        return pd.read_excel(buf, sheet_name=xls.sheet_names[0]), False
    return make_simulated_transactions(), True


def preprocess_and_rfm(raw_df: pd.DataFrame):
    """تنفيذ خطوات التنظيف وحساب RFM والتحويل اللوغاريتمي وStandardScaler بأمان."""
    df_work = raw_df.copy()
    df_work["InvoiceDate"] = pd.to_datetime(df_work["InvoiceDate"], errors="coerce")
    df_work["Year"] = df_work["InvoiceDate"].dt.year
    df_work["Month"] = df_work["InvoiceDate"].dt.month
    df_work["DayOfWeek"] = df_work["InvoiceDate"].dt.day_name()
    df_work["DayOfWeek_num"] = df_work["InvoiceDate"].dt.dayofweek
    df_work["Hour"] = df_work["InvoiceDate"].dt.hour

    if "InvoiceNo" in df_work.columns:
        invoice_str = df_work["InvoiceNo"].astype(str).str.strip()
        df_work["Invoice_ID"] = invoice_str
        df_work = df_work.drop(columns=["InvoiceNo"])
    elif "Invoice_ID" in df_work.columns:
        invoice_str = df_work["Invoice_ID"].astype(str).str.strip()
    else:
        invoice_str = pd.Series([f"INV_{i}" for i in range(len(df_work))], index=df_work.index)
        df_work["Invoice_ID"] = invoice_str

    df_work["Is_Cancelled"] = invoice_str.str.startswith("C")
    df_work["Is_UK"] = df_work["Country"] == "United Kingdom"
    df_work["TotalLineRevenue"] = df_work["Quantity"] * df_work["UnitPrice"]

    df_dedup = df_work.drop_duplicates().copy()
    valid_tx = df_dedup[
        (~df_dedup["Is_Cancelled"])
        & (df_dedup["Quantity"] > 0)
        & (df_dedup["UnitPrice"] > 0)
        & (df_dedup["CustomerID"].notna())
        & (df_dedup["InvoiceDate"].notna())
    ].copy()
    valid_tx["CustomerID"] = valid_tx["CustomerID"].astype("int64")

    snapshot_date = valid_tx["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = valid_tx.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("Invoice_ID", "nunique"),
        Monetary=("TotalLineRevenue", "sum"),
        Country=("Country", "first"),
    )

    rfm_log = np.log1p(rfm[["Recency", "Frequency", "Monetary"]].clip(lower=0))
    scaler = StandardScaler()
    rfm_scaled_array = scaler.fit_transform(rfm_log)
    rfm_scaled = pd.DataFrame(
        rfm_scaled_array,
        index=rfm.index,
        columns=["Recency_scaled", "Frequency_scaled", "Monetary_scaled"],
    )
    return df_work, df_dedup, rfm, rfm_log, scaler, rfm_scaled


def assign_marketing_segments(rfm_df: pd.DataFrame, lang: str) -> pd.DataFrame:
    """ترتيب مجموعات K-Means وربطها بالشرائح والخطط التسويقية حسب القيم السلوكية."""
    t = UI_TEXT[lang]
    ordered_clusters = (
        rfm_df.groupby("Cluster")["Monetary"].mean().sort_values(ascending=False).index.tolist()
    )
    seg_names = [t["seg_champions"], t["seg_loyal"], t["seg_new"], t["seg_hib"]]
    seg_actions = [t["act_champions"], t["act_loyal"], t["act_new"], t["act_hib"]]

    cluster_to_seg = {}
    cluster_to_act = {}
    for idx, cl in enumerate(ordered_clusters):
        k_idx = min(idx, len(seg_names) - 1)
        cluster_to_seg[cl] = seg_names[k_idx]
        cluster_to_act[cl] = seg_actions[k_idx]

    out = rfm_df.copy()
    out["Segment"] = out["Cluster"].map(cluster_to_seg)
    out["Marketing_Action"] = out["Cluster"].map(cluster_to_act)
    return out


# الشريط الجانبي للغة والإعدادات
with st.sidebar:
    lang_choice = st.radio(
        UI_TEXT["ar"]["lang_label"],
        options=["ar", "en"],
        format_func=lambda x: "العربية" if x == "ar" else "English",
        horizontal=True,
    )
    t = UI_TEXT[lang_choice]
    st.markdown("---")
    st.header(t["sidebar_settings"])
    st.caption(t["sidebar_hint"])
    uploaded_file = st.file_uploader(
        t["upload_label"],
        type=["xlsx", "csv"],
        help=t["upload_help"],
    )
    n_clusters = st.slider(t["n_clusters"], min_value=2, max_value=8, value=4, step=1)
    test_size = st.slider(t["test_size"], min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    db_eps = st.slider(t["dbscan_eps"], min_value=0.2, max_value=1.2, value=0.5, step=0.05)
    db_min_samples = st.slider(t["dbscan_min"], min_value=5, max_value=30, value=10, step=1)

if lang_choice == "ar":
    st.markdown('<div dir="rtl">', unsafe_allow_html=True)

st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-eyebrow">{t["eyebrow"]}</div>
        <h1 class="hero-title">{t["title"]}</h1>
        <p class="hero-subtitle">{t["subtitle"]}</p>
    </div>
    """,
    unsafe_allow_html=True,
)

raw_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
raw_name = uploaded_file.name if uploaded_file is not None else None
raw_df, is_simulated = load_raw_data(raw_bytes, raw_name)

if is_simulated:
    st.info(t["demo_banner"])
else:
    st.success(t["real_banner"])

df_work, df_dedup, rfm, rfm_log, scaler, rfm_scaled = preprocess_and_rfm(raw_df)

km_full = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
full_km_labels = km_full.fit_predict(rfm_scaled)
rfm["Cluster"] = full_km_labels
rfm = assign_marketing_segments(rfm, lang_choice)

X_train, X_test = train_test_split(rfm_scaled, test_size=test_size, random_state=42)

km_tr = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
tr_km_lbl = km_tr.fit_predict(X_train)
te_km_lbl = km_tr.predict(X_test)

hc_tr = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
tr_hc_lbl = hc_tr.fit_predict(X_train)
te_hc_lbl = hc_tr.fit_predict(X_test)

db_tr = DBSCAN(eps=db_eps, min_samples=db_min_samples)
tr_db_lbl = db_tr.fit_predict(X_train)
te_db_lbl = db_tr.fit_predict(X_test)

seg_options = [t["all_segments"]] + sorted(rfm["Segment"].unique().tolist())
selected_seg = st.selectbox(t["segment_filter"], options=seg_options)
rfm_view = rfm if selected_seg == t["all_segments"] else rfm[rfm["Segment"] == selected_seg]
rfm_scaled_view = rfm_scaled.loc[rfm_view.index]

sil_val = silhouette_score(rfm_scaled_view, rfm_view["Cluster"]) if rfm_view["Cluster"].nunique() >= 2 else 0.0

k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(kpi_card_html(t["kpi_customers"], f"{len(rfm_view):,}", t["kpi_sub_cust"], False), unsafe_allow_html=True)
k2.markdown(kpi_card_html(t["kpi_revenue"], f"{rfm_view['Monetary'].sum():,.2f}", t["kpi_sub_rev"], True), unsafe_allow_html=True)
k3.markdown(kpi_card_html(t["kpi_recency"], f"{rfm_view['Recency'].mean():.1f}", t["kpi_sub_rec"], False), unsafe_allow_html=True)
k4.markdown(kpi_card_html(t["kpi_freq"], f"{rfm_view['Frequency'].mean():.2f}", t["kpi_sub_freq"], True), unsafe_allow_html=True)
k5.markdown(kpi_card_html(t["kpi_sil"], f"{sil_val:.4f}", t["kpi_sub_sil"], False), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        t["tab_overview"],
        t["tab_eda"],
        t["tab_models"],
        t["tab_marketing"],
        t["tab_export"],
    ]
)

with tab1:
    section_header(t["sec_tables"], t["sec_tables_desc"])
    c_left, c_right = st.columns(2)
    with c_left:
        st.caption(t["rfm_raw_title"])
        st.dataframe(rfm_view[["Recency", "Frequency", "Monetary", "Cluster", "Segment"]].head(10), use_container_width=True)
    with c_right:
        st.caption(t["rfm_scaled_title"])
        st.dataframe(rfm_scaled_view.head(10).round(3), use_container_width=True)

    section_header(t["sec_k_eval"], t["sec_k_desc"])
    ks = list(range(2, 9))
    inertias, sils = [], []
    for k_cand in ks:
        km_c = KMeans(n_clusters=k_cand, random_state=42, n_init=10)
        lbl_c = km_c.fit_predict(rfm_scaled)
        inertias.append(float(km_c.inertia_))
        sils.append(float(silhouette_score(rfm_scaled, lbl_c)))

    cluster_rev = (
        rfm.groupby("Cluster", as_index=False)["Monetary"]
        .sum()
        .sort_values("Cluster")
    )
    cluster_rev["Rev_Pct"] = cluster_rev["Monetary"] / cluster_rev["Monetary"].sum() * 100.0

    fig_k = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(t["elbow_title"], t["sil_k_title"], t["rev_share_title"]),
    )
    fig_k.add_trace(
        go.Scatter(
            x=ks,
            y=inertias,
            mode="lines+markers",
            line=dict(color="#38bdf8", width=3),
            marker=dict(size=8, color="#38bdf8"),
        ),
        row=1,
        col=1,
    )
    fig_k.add_vline(x=n_clusters, line_dash="dash", line_color="#ef4444", row=1, col=1)

    fig_k.add_trace(
        go.Scatter(
            x=ks,
            y=sils,
            mode="lines+markers",
            line=dict(color="#f87171", width=3),
            marker=dict(size=8, symbol="square", color="#f87171"),
        ),
        row=1,
        col=2,
    )
    fig_k.add_vline(x=n_clusters, line_dash="dash", line_color="#38bdf8", row=1, col=2)

    bar_palette = ["#ef4444", "#3b82f6", "#06b6d4", "#f97316", "#a855f7", "#22c55e", "#eab308", "#ec4899"]
    fig_k.add_trace(
        go.Bar(
            x=[f"Cluster {c}" for c in cluster_rev["Cluster"]],
            y=cluster_rev["Rev_Pct"].round(2),
            marker=dict(color=bar_palette[: len(cluster_rev)]),
            text=[f"{v:.1f}%" for v in cluster_rev["Rev_Pct"]],
            textposition="outside",
        ),
        row=1,
        col=3,
    )
    fig_k.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(10,17,32,0.72)",
        plot_bgcolor="rgba(15,23,42,0.88)",
        height=440,
        showlegend=False,
    )
    st.plotly_chart(fig_k, use_container_width=True)

with tab2:
    section_header(t["dist_title"], t["dist_desc"])
    rfm_log_view = rfm_log.loc[rfm_view.index].copy()
    rfm_log_view["Segment"] = rfm_view["Segment"]

    d1, d2, d3 = st.columns(3)
    with d1:
        st.plotly_chart(
            px.histogram(
                rfm_log_view,
                x="Recency",
                color="Segment",
                nbins=30,
                template="plotly_dark",
                color_discrete_sequence=["#38bdf8", "#ef4444", "#3b82f6", "#f97316"],
            ),
            use_container_width=True,
        )
    with d2:
        st.plotly_chart(
            px.histogram(
                rfm_log_view,
                x="Frequency",
                color="Segment",
                nbins=30,
                template="plotly_dark",
                color_discrete_sequence=["#38bdf8", "#ef4444", "#3b82f6", "#f97316"],
            ),
            use_container_width=True,
        )
    with d3:
        st.plotly_chart(
            px.histogram(
                rfm_log_view,
                x="Monetary",
                color="Segment",
                nbins=30,
                template="plotly_dark",
                color_discrete_sequence=["#38bdf8", "#ef4444", "#3b82f6", "#f97316"],
            ),
            use_container_width=True,
        )

    section_header(t["sec_corr"])
    c_tx, c_rfm = st.columns(2)
    tx_cols = [
        "Quantity",
        "UnitPrice",
        "TotalLineRevenue",
        "Month",
        "DayOfWeek_num",
        "Hour",
        "Is_Cancelled",
        "Is_UK",
    ]
    tx_corr = df_dedup[tx_cols].corr().round(2)

    rfm_plus_log = pd.concat(
        [
            rfm[["Recency", "Frequency", "Monetary"]],
            rfm_log.rename(
                columns={
                    "Recency": "Log_Recency",
                    "Frequency": "Log_Frequency",
                    "Monetary": "Log_Monetary",
                }
            ),
        ],
        axis=1,
    )
    rfm_corr = rfm_plus_log.corr().round(2)

    with c_tx:
        st.caption(t["corr_tx_title"])
        fig_ctx = px.imshow(
            tx_corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            template="plotly_dark",
        )
        fig_ctx.update_layout(height=430)
        st.plotly_chart(fig_ctx, use_container_width=True)

    with c_rfm:
        st.caption(t["corr_rfm_title"])
        fig_crfm = px.imshow(
            rfm_corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            template="plotly_dark",
        )
        fig_crfm.update_layout(height=430)
        st.plotly_chart(fig_crfm, use_container_width=True)

    st.caption(t["scatter_3d_title"])
    fig_3d = px.scatter_3d(
        rfm_log_view.reset_index(),
        x="Recency",
        y="Frequency",
        z="Monetary",
        color="Segment",
        hover_name="CustomerID",
        opacity=0.78,
        template="plotly_dark",
        color_discrete_sequence=["#ef4444", "#38bdf8", "#3b82f6", "#f97316"],
    )
    fig_3d.update_layout(height=520)
    st.plotly_chart(fig_3d, use_container_width=True)

with tab3:
    section_header(t["train_test_title"], t["train_test_desc"])
    model_names = ["K-Means", "Hierarchical (Ward)", "DBSCAN"]

    def safe_cluster_metrics(data_x: pd.DataFrame, labels_arr: np.ndarray, is_db: bool = False):
        if is_db:
            mask = labels_arr != -1
            sub_x = data_x[mask]
            sub_l = labels_arr[mask]
        else:
            sub_x = data_x
            sub_l = labels_arr
        if len(sub_x) < 3 or len(set(sub_l)) < 2:
            return 0.0, 0.0, 0.0
        return (
            float(silhouette_score(sub_x, sub_l)),
            float(calinski_harabasz_score(sub_x, sub_l)),
            float(davies_bouldin_score(sub_x, sub_l)),
        )

    tr_m_km = safe_cluster_metrics(X_train, tr_km_lbl, False)
    te_m_km = safe_cluster_metrics(X_test, te_km_lbl, False)
    tr_m_hc = safe_cluster_metrics(X_train, tr_hc_lbl, False)
    te_m_hc = safe_cluster_metrics(X_test, te_hc_lbl, False)
    tr_m_db = safe_cluster_metrics(X_train, tr_db_lbl, True)
    te_m_db = safe_cluster_metrics(X_test, te_db_lbl, True)

    tr_sil_list = [tr_m_km[0], tr_m_hc[0], tr_m_db[0]]
    te_sil_list = [te_m_km[0], te_m_hc[0], te_m_db[0]]
    tr_ch_list = [tr_m_km[1], tr_m_hc[1], tr_m_db[1]]
    te_ch_list = [te_m_km[1], te_m_hc[1], te_m_db[1]]
    tr_db_list = [tr_m_km[2], tr_m_hc[2], tr_m_db[2]]
    te_db_list = [te_m_km[2], te_m_hc[2], te_m_db[2]]

    fig_tt = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Silhouette Score", "Calinski-Harabasz", "Davies-Bouldin"),
    )
    for col_i, (tr_v, te_v) in enumerate(
        [(tr_sil_list, te_sil_list), (tr_ch_list, te_ch_list), (tr_db_list, te_db_list)],
        start=1,
    ):
        fig_tt.add_trace(
            go.Bar(
                name="Train",
                x=model_names,
                y=np.round(tr_v, 3),
                marker_color="#38bdf8",
                showlegend=(col_i == 1),
            ),
            row=1,
            col=col_i,
        )
        fig_tt.add_trace(
            go.Bar(
                name="Test",
                x=model_names,
                y=np.round(te_v, 3),
                marker_color="#ef4444",
                showlegend=(col_i == 1),
            ),
            row=1,
            col=col_i,
        )
    fig_tt.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="rgba(10,17,32,0.72)",
        plot_bgcolor="rgba(15,23,42,0.88)",
        height=420,
    )
    st.plotly_chart(fig_tt, use_container_width=True)

    raw_s = np.array(te_sil_list)
    raw_c = np.array(te_ch_list)
    raw_d = np.array(te_db_list)
    n_s = (raw_s - raw_s.min()) / (raw_s.max() - raw_s.min() + 1e-9) * 100.0
    n_c = (raw_c - raw_c.min()) / (raw_c.max() - raw_c.min() + 1e-9) * 100.0
    n_d = (raw_d.max() - raw_d) / (raw_d.max() - raw_d.min() + 1e-9) * 100.0
    overall_scores = 0.40 * n_s + 0.35 * n_c + 0.25 * n_d

    st.caption(t["best_model_title"])
    fig_best = px.bar(
        x=overall_scores.round(1),
        y=model_names,
        orientation="h",
        text=[f"{v:.1f} / 100" for v in overall_scores],
        color=overall_scores,
        color_continuous_scale=["#ef4444", "#3b82f6", "#22c55e"],
        template="plotly_dark",
    )
    fig_best.update_layout(height=290, xaxis_title="Score (0 - 100)", yaxis_title="")
    st.plotly_chart(fig_best, use_container_width=True)

    section_header(t["cls_metrics_title"], t["cls_desc"])
    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
        rfm_scaled,
        full_km_labels,
        test_size=test_size,
        random_state=42,
        stratify=full_km_labels,
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_tr_c, y_tr_c)
    y_pred_c = clf.predict(X_te_c)

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi_card_html("Accuracy", f"{accuracy_score(y_te_c, y_pred_c):.4f}", "Weighted test accuracy", False), unsafe_allow_html=True)
    m2.markdown(kpi_card_html("Precision", f"{precision_score(y_te_c, y_pred_c, average='weighted', zero_division=0):.4f}", "Weighted test precision", True), unsafe_allow_html=True)
    m3.markdown(kpi_card_html("Recall", f"{recall_score(y_te_c, y_pred_c, average='weighted', zero_division=0):.4f}", "Weighted test recall", False), unsafe_allow_html=True)
    m4.markdown(kpi_card_html("F1 Score", f"{f1_score(y_te_c, y_pred_c, average='weighted', zero_division=0):.4f}", "Weighted test F1", True), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    cm = confusion_matrix(y_te_c, y_pred_c)
    cm_labels = [f"Cluster {c}" for c in sorted(np.unique(full_km_labels))]
    fig_cm = px.imshow(
        cm,
        x=cm_labels,
        y=cm_labels,
        text_auto=True,
        color_continuous_scale="Blues",
        template="plotly_dark",
        title=t["cm_title"],
    )
    fig_cm.update_layout(height=360, xaxis_title="Predicted", yaxis_title="Actual")
    st.plotly_chart(fig_cm, use_container_width=True)

with tab4:
    section_header(t["mkt_table_title"], t["mkt_desc"])
    seg_summary = (
        rfm.groupby(["Cluster", "Segment", "Marketing_Action"], as_index=False)
        .agg(
            Customers=("Recency", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
            Total_Revenue=("Monetary", "sum"),
        )
        .round(2)
    )
    seg_summary["Revenue_Share_%"] = (
        seg_summary["Total_Revenue"] / seg_summary["Total_Revenue"].sum() * 100.0
    ).round(2)
    st.dataframe(seg_summary, use_container_width=True)

    fig_seg_bar = px.bar(
        seg_summary,
        x="Segment",
        y="Total_Revenue",
        color="Segment",
        text="Revenue_Share_%",
        template="plotly_dark",
        color_discrete_sequence=["#ef4444", "#38bdf8", "#3b82f6", "#f97316"],
    )
    fig_seg_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_seg_bar.update_layout(height=410, showlegend=False)
    st.plotly_chart(fig_seg_bar, use_container_width=True)

with tab5:
    section_header(t["export_title"], t["export_desc"])
    export_df = rfm.reset_index()
    csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")

    scaler_buf = io.BytesIO()
    joblib.dump(scaler, scaler_buf)
    scaler_buf.seek(0)

    km_buf = io.BytesIO()
    joblib.dump(km_full, km_buf)
    km_buf.seek(0)

    d_col1, d_col2, d_col3 = st.columns(3)
    d_col1.download_button(
        label=t["download_csv"],
        data=csv_bytes,
        file_name="rfm_segmented_customers.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d_col2.download_button(
        label=t["download_scaler"],
        data=scaler_buf.getvalue(),
        file_name="rfm_scaler.joblib",
        mime="application/octet-stream",
        use_container_width=True,
    )
    d_col3.download_button(
        label=t["download_km"],
        data=km_buf.getvalue(),
        file_name="kmeans_rfm_model.joblib",
        mime="application/octet-stream",
        use_container_width=True,
    )

    section_header(t["predictor_title"], t["predictor_desc"])
    p_col1, p_col2, p_col3 = st.columns(3)
    in_r = p_col1.number_input(t["input_recency"], min_value=0.0, max_value=1000.0, value=15.0, step=1.0)
    in_f = p_col2.number_input(t["input_freq"], min_value=1.0, max_value=500.0, value=8.0, step=1.0)
    in_m = p_col3.number_input(t["input_mon"], min_value=0.0, max_value=1000000.0, value=2500.0, step=50.0)

    if st.button(t["predict_btn"], type="primary"):
        sample_log = np.log1p([[in_r, in_f, in_m]])
        sample_scaled = scaler.transform(sample_log)
        pred_cluster = int(km_full.predict(sample_scaled)[0])
        matched_rows = rfm[rfm["Cluster"] == pred_cluster]
        pred_seg_name = matched_rows["Segment"].iloc[0]
        pred_act_text = matched_rows["Marketing_Action"].iloc[0]
        st.success(f"{t['pred_result']} **{pred_seg_name}** (Cluster {pred_cluster})")
        st.info(f"{t['pred_action']} {pred_act_text}")

st.markdown(f'<div class="app-footer">{t["footer_note"]}</div>', unsafe_allow_html=True)

if lang_choice == "ar":
    st.markdown("</div>", unsafe_allow_html=True)
