import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier
from catboost import CatBoostClassifier
import shap

def build_diabetes_estimators():
    """Create fresh estimators for leakage-safe cross-validation."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=500,
            random_state=42,
            class_weight="balanced",
            min_samples_leaf=2,
            n_jobs=-1
        ),
        "CatBoost": CatBoostClassifier(
            iterations=600,
            depth=5,
            learning_rate=0.03,
            loss_function="Logloss",
            eval_metric="AUC",
            auto_class_weights="Balanced",
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            thread_count=1
        )
    }


def run_stratified_cv(X, y):
    """Return fold metrics and out-of-fold positive-class probabilities."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }
    summary_rows = []
    fold_rows = []
    oof_probabilities = {}

    for model_name, estimator in build_diabetes_estimators().items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", estimator)
        ])
        scores = cross_validate(
            pipeline, X, y, cv=cv, scoring=scoring,
            return_train_score=False, n_jobs=1, error_score="raise"
        )
        summary = {"Model": model_name}
        for metric in scoring:
            vals = scores[f"test_{metric}"]
            summary[f"{metric.upper()} mean"] = float(np.mean(vals))
            summary[f"{metric.upper()} std"] = float(np.std(vals, ddof=1))
            for fold_no, value in enumerate(vals, start=1):
                fold_rows.append({
                    "Model": model_name,
                    "Fold": fold_no,
                    "Metric": metric.upper(),
                    "Score": float(value)
                })
        summary_rows.append(summary)

        # Every row receives a probability from a model that did not train on it.
        oof = cross_val_predict(
            pipeline, X, y, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        oof_probabilities[model_name] = oof

    return pd.DataFrame(summary_rows).set_index("Model"), pd.DataFrame(fold_rows), oof_probabilities


def normalize_binary_shap_values(raw_values):
    """Normalize SHAP output across common SHAP versions for binary classifiers."""
    if isinstance(raw_values, list):
        return np.asarray(raw_values[1] if len(raw_values) > 1 else raw_values[0])
    arr = np.asarray(raw_values)
    if arr.ndim == 3:
        # SHAP versions may return (rows, features, classes).
        return arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    return arr


st.set_page_config(
    page_title="AI Healthcare Intelligence",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 AI Healthcare Intelligence")
st.caption("Global disease burden analysis, diabetes classification, COVID-19 comparison and tuberculosis trends")
st.warning(
    "Educational research prototype only. It is not a medical diagnostic tool. "
    "Dataset counts and model outputs should not be interpreted as individual medical advice."
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

def read_csv_upload(uploaded_file, default_path):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    if default_path.exists():
        return pd.read_csv(default_path)
    return None

def clean_numeric(series):
    return pd.to_numeric(series, errors="coerce")

def show_dataset_status(name, df):
    st.subheader(name)
    a, b, c = st.columns(3)
    a.metric("Rows", f"{df.shape[0]:,}")
    b.metric("Columns", f"{df.shape[1]:,}")
    c.metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
    with st.expander(f"Preview {name}"):
        st.dataframe(df.head(10), use_container_width=True)
        st.write("Column names:", list(df.columns))
        st.write("Missing values by column:")
        st.dataframe(df.isna().sum().rename("Missing values"))

with st.sidebar:
    st.header("Upload your datasets")
    deaths_file = st.file_uploader("Annual deaths by cause CSV", type=["csv"], key="deaths")
    diabetes_file = st.file_uploader("Diabetes dataset CSV", type=["csv"], key="diabetes")
    covid_file = st.file_uploader("Country-wise COVID-19 CSV", type=["csv"], key="covid")
    tb_file = st.file_uploader("Tuberculosis incidence CSV", type=["csv"], key="tb")
    st.divider()
    st.caption("If no file is uploaded, the app tries to load matching files from the project's data/ folder.")

deaths = read_csv_upload(deaths_file, DATA_DIR / "annual-number-of-deaths-by-cause.csv")
diabetes = read_csv_upload(diabetes_file, DATA_DIR / "diabetes_dataset.csv")
covid = read_csv_upload(covid_file, DATA_DIR / "country_wise_latest.csv")
tb = read_csv_upload(tb_file, DATA_DIR / "incidenceoftuberculosis new.csv")

tabs = st.tabs([
    "Overview",
    "Global deaths",
    "Diabetes AI",
    "COVID-19",
    "Tuberculosis",
    "Data quality"
])

with tabs[0]:
    st.header("Project overview")
    loaded = {
        "Annual deaths": deaths,
        "Diabetes": diabetes,
        "COVID-19": covid,
        "Tuberculosis": tb
    }
    cols = st.columns(4)
    for col, (name, frame) in zip(cols, loaded.items()):
        if frame is not None:
            col.metric(name, f"{len(frame):,} rows")
        else:
            col.metric(name, "Not loaded")
    st.markdown("""
    **What this application does**
    - Ranks recorded causes of death in the global aggregate.
    - Trains and evaluates a diabetes classification model.
    - Compares country-level COVID-19 counts and rates.
    - Examines tuberculosis incidence values over time when the source values can be parsed safely.
    """)
    st.info("These four datasets have different units and populations. They are analyzed separately rather than merged into one training table.")

with tabs[1]:
    st.header("Global deaths by cause")
    if deaths is None:
        st.info("Upload the annual deaths CSV in the sidebar.")
    else:
        required = {"Entity", "Year"}
        if not required.issubset(deaths.columns):
            st.error(f"Missing required columns: {required - set(deaths.columns)}")
        else:
            death_cols = [c for c in deaths.columns if c.startswith("Deaths -")]
            world = deaths[deaths["Entity"].astype(str).str.strip().str.casefold().eq("world")].copy()
            if world.empty:
                st.warning("No row with Entity='World' was found. Choose a country/region in the data-quality tab or inspect the dataset.")
            elif not death_cols:
                st.warning("No columns beginning with 'Deaths -' were found.")
            else:
                world["Year"] = clean_numeric(world["Year"])
                years = sorted(world["Year"].dropna().astype(int).unique())
                selected_year = st.select_slider("Select year", options=years, value=max(years))
                row = world[world["Year"].eq(selected_year)].iloc[0]
                ranking = pd.Series({c.replace("Deaths - ", "").replace(" - Sex: Both - Age: All Ages (Number)", ""): clean_numeric(pd.Series([row[c]])).iloc[0] for c in death_cols})
                ranking = ranking.dropna().sort_values(ascending=False)
                if not ranking.empty:
                    st.metric("Selected year", str(selected_year))
                    st.subheader(f"Top 10 recorded causes of death — {selected_year}")
                    st.dataframe(ranking.head(10).rename("Deaths").to_frame(), use_container_width=True)
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ranking.head(10).sort_values().plot(kind="barh", ax=ax)
                    ax.set_xlabel("Recorded deaths")
                    ax.set_ylabel("Cause")
                    ax.set_title(f"Global deaths by cause ({selected_year})")
                    st.pyplot(fig)
                    st.caption("Counts are from the dataset's World aggregate. They are not prevalence counts and do not directly measure individual disease severity.")
                else:
                    st.warning("No numeric death values could be read for this year.")

with tabs[2]:
    st.header("Diabetes AI: model comparison and explainability")
    st.caption("Models predict the dataset's Outcome label (0 or 1). This is an educational dataset exercise, not a clinical diagnostic system.")
    if diabetes is None:
        st.info("Upload the diabetes CSV in the sidebar.")
    else:
        target = "Outcome"
        if target not in diabetes.columns:
            st.error("The expected target column 'Outcome' was not found. Check the dataset columns.")
        else:
            data = diabetes.copy()
            data = data.dropna(subset=[target])
            y = data[target].astype(int)
            X = data.drop(columns=[target])
            numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
            if len(numeric_cols) != X.shape[1]:
                st.error("This version expects numeric predictor columns. Encode categorical columns before training.")
            elif y.nunique(dropna=True) < 2:
                st.error("The target must contain at least two classes.")
            else:
                # In this dataset, zero values for these fields are treated as missing placeholders.
                zero_as_missing = [c for c in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"] if c in X.columns]
                for col in zero_as_missing:
                    X.loc[X[col].eq(0), col] = np.nan

                st.subheader("Dataset target distribution")
                st.bar_chart(y.value_counts().sort_index())
                st.caption("Outcome 0 and 1 are the labels supplied by the Kaggle dataset. Zero measurements in selected clinical fields are imputed; the imputer is fitted on training data only.")

                test_size = st.slider("Test set proportion", 0.15, 0.35, 0.20, 0.05, key="diabetes_test_size")
                st.info("Both models use the same stratified train/test split, making the comparison fairer. The test set is held out from model fitting.")

                if st.button("Train and compare Random Forest + CatBoost", type="primary"):
                    try:
                        X_train, X_test, y_train, y_test = train_test_split(
                            X, y, test_size=test_size, random_state=42, stratify=y
                        )
                        imputer = SimpleImputer(strategy="median")
                        X_train_imp = pd.DataFrame(
                            imputer.fit_transform(X_train), columns=X.columns, index=X_train.index
                        )
                        X_test_imp = pd.DataFrame(
                            imputer.transform(X_test), columns=X.columns, index=X_test.index
                        )

                        rf = RandomForestClassifier(
                            n_estimators=500, random_state=42,
                            class_weight="balanced", min_samples_leaf=2,
                            n_jobs=-1
                        )
                        cb = CatBoostClassifier(
                            iterations=600, depth=5, learning_rate=0.03,
                            loss_function="Logloss", eval_metric="AUC",
                            auto_class_weights="Balanced", random_seed=42,
                            verbose=False, allow_writing_files=False
                        )
                        rf.fit(X_train_imp, y_train)
                        cb.fit(X_train_imp, y_train)

                        models = {"Random Forest": rf, "CatBoost": cb}
                        rows = []
                        predictions = {}
                        for name, fitted_model in models.items():
                            pred = np.asarray(fitted_model.predict(X_test_imp)).reshape(-1).astype(int)
                            predictions[name] = pred
                            rows.append({
                                "Model": name,
                                "Accuracy": accuracy_score(y_test, pred),
                                "Precision": precision_score(y_test, pred, pos_label=1, zero_division=0),
                                "Recall": recall_score(y_test, pred, pos_label=1, zero_division=0),
                                "F1-score": f1_score(y_test, pred, pos_label=1, zero_division=0),
                            })
                        comparison = pd.DataFrame(rows).set_index("Model")
                        st.session_state["diabetes_models"] = models
                        st.session_state["diabetes_imputer"] = imputer
                        st.session_state["diabetes_columns"] = list(X.columns)
                        st.session_state["diabetes_X_test"] = X_test_imp
                        st.session_state["diabetes_y_test"] = y_test
                        st.session_state["diabetes_predictions"] = predictions
                        st.session_state["diabetes_comparison"] = comparison
                        st.session_state["diabetes_zero_missing"] = zero_as_missing
                        st.success("Both models trained and evaluated on the same held-out test set.")
                    except Exception as exc:
                        st.error(f"Training failed: {exc}")

                if "diabetes_comparison" in st.session_state:
                    comparison = st.session_state["diabetes_comparison"]
                    st.subheader("Model performance comparison")
                    st.dataframe(comparison.style.format("{:.3f}"), use_container_width=True)
                    st.bar_chart(comparison[["Accuracy", "Precision", "Recall", "F1-score"]])
                    st.caption("Metrics are dataset-specific estimates from one train/test split. Compare recall and F1-score as well as accuracy, especially because the classes are imbalanced.")

                    model_choice = st.selectbox("Inspect model", ["CatBoost", "Random Forest"], key="diabetes_model_choice")
                    selected_model = st.session_state["diabetes_models"][model_choice]
                    X_test_imp = st.session_state["diabetes_X_test"]
                    y_test = st.session_state["diabetes_y_test"]
                    pred = st.session_state["diabetes_predictions"][model_choice]

                    st.subheader(f"{model_choice}: evaluation")
                    c1, c2, c3, c4 = st.columns(4)
                    metrics = comparison.loc[model_choice]
                    c1.metric("Accuracy", f"{metrics['Accuracy']:.1%}")
                    c2.metric("Precision", f"{metrics['Precision']:.1%}")
                    c3.metric("Recall", f"{metrics['Recall']:.1%}")
                    c4.metric("F1-score", f"{metrics['F1-score']:.1%}")
                    st.code(classification_report(y_test, pred, zero_division=0))

                    cm = confusion_matrix(y_test, pred, labels=[0, 1])
                    fig, ax = plt.subplots(figsize=(5, 4))
                    ax.imshow(cm, cmap="Blues")
                    ax.set_title(f"{model_choice} confusion matrix")
                    ax.set_xlabel("Predicted label")
                    ax.set_ylabel("Actual label")
                    ax.set_xticks([0, 1], labels=["0", "1"])
                    ax.set_yticks([0, 1], labels=["0", "1"])
                    for (i, j), value in np.ndenumerate(cm):
                        ax.text(j, i, str(value), ha="center", va="center")
                    st.pyplot(fig)

                    st.subheader("Feature importance")
                    fi = pd.Series(selected_model.feature_importances_, index=X_test_imp.columns).sort_values(ascending=False)
                    st.bar_chart(fi)

                    st.subheader("SHAP explainability")
                    st.write("SHAP estimates how each input feature contributes to the model output for the selected observations. These are model explanations, not proof of medical causation.")
                    shap_rows = st.slider("Number of test records to explain", 10, min(100, len(X_test_imp)), min(40, len(X_test_imp)), 10, key="shap_rows")
                    if st.button("Generate SHAP explanations", key="generate_shap"):
                        try:
                            with st.spinner("Calculating SHAP values..."):
                                sample = X_test_imp.iloc[:shap_rows]
                                if model_choice == "CatBoost":
                                    explainer = shap.TreeExplainer(selected_model)
                                    shap_values = explainer.shap_values(sample)
                                    if isinstance(shap_values, list):
                                        shap_matrix = np.asarray(shap_values[1 if len(shap_values) > 1 else 0])
                                    else:
                                        shap_array = np.asarray(shap_values)
                                        if shap_array.ndim == 3:
                                            shap_matrix = shap_array[:, :, 1] if shap_array.shape[2] > 1 else shap_array[:, :, 0]
                                        else:
                                            shap_matrix = shap_array
                                else:
                                    # TreeExplainer also supports Random Forest; select class 1 for binary classification.
                                    explainer = shap.TreeExplainer(selected_model)
                                    shap_values = explainer.shap_values(sample)
                                    if isinstance(shap_values, list):
                                        shap_matrix = np.asarray(shap_values[1 if len(shap_values) > 1 else 0])
                                    else:
                                        shap_array = np.asarray(shap_values)
                                        if shap_array.ndim == 3:
                                            shap_matrix = shap_array[:, :, 1] if shap_array.shape[2] > 1 else shap_array[:, :, 0]
                                        else:
                                            shap_matrix = shap_array
                                mean_abs = pd.Series(np.abs(shap_matrix).mean(axis=0), index=sample.columns).sort_values(ascending=True)
                                fig, ax = plt.subplots(figsize=(8, 5))
                                mean_abs.plot(kind="barh", ax=ax)
                                ax.set_title(f"Mean absolute SHAP values — {model_choice}")
                                ax.set_xlabel("Mean |SHAP value|")
                                st.pyplot(fig)
                                st.dataframe(mean_abs.sort_values(ascending=False).rename("Mean absolute SHAP value").to_frame(), use_container_width=True)
                                st.success("SHAP explanation generated.")
                        except Exception as exc:
                            st.error(f"SHAP calculation failed: {exc}. Check that CatBoost and SHAP are installed and restart Streamlit.")

                    st.divider()
                    st.header("Model reliability — stratified 5-fold cross-validation")
                    st.caption("Each fold preserves class proportions. Imputation is fitted inside each training fold to avoid data leakage.")
                    if st.button("Run 5-fold cross-validation", key="run_diabetes_cv"):
                        try:
                            with st.spinner("Running five-fold validation for both models..."):
                                cv_summary, cv_folds, cv_oof = run_stratified_cv(X, y)
                                st.session_state["diabetes_cv_summary"] = cv_summary
                                st.session_state["diabetes_cv_folds"] = cv_folds
                                st.session_state["diabetes_cv_oof"] = cv_oof
                                st.session_state["diabetes_cv_actual"] = y.reset_index(drop=True)
                            st.success("Five-fold cross-validation completed.")
                        except Exception as exc:
                            st.error(f"Cross-validation failed: {exc}")

                    if "diabetes_cv_summary" in st.session_state:
                        cv_summary = st.session_state["diabetes_cv_summary"]
                        st.subheader("Mean score ± standard deviation across folds")
                        st.dataframe(cv_summary.style.format("{:.3f}"), use_container_width=True)
                        cv_chart = cv_summary[["ACCURACY mean", "PRECISION mean", "RECALL mean", "F1 mean", "ROC_AUC mean"]].rename(columns={
                            "ACCURACY mean": "Accuracy", "PRECISION mean": "Precision",
                            "RECALL mean": "Recall", "F1 mean": "F1", "ROC_AUC mean": "ROC-AUC"
                        })
                        st.bar_chart(cv_chart.T)
                        with st.expander("View individual fold scores"):
                            st.dataframe(st.session_state["diabetes_cv_folds"], use_container_width=True)

                        st.subheader("ROC curves — out-of-fold predictions")
                        cv_actual = st.session_state["diabetes_cv_actual"]
                        cv_probs = st.session_state["diabetes_cv_oof"]
                        fig, ax = plt.subplots(figsize=(8, 5))
                        for cv_name, probabilities in cv_probs.items():
                            fpr, tpr, _ = roc_curve(cv_actual, probabilities)
                            pooled_auc = roc_auc_score(cv_actual, probabilities)
                            ax.plot(fpr, tpr, label=f"{cv_name} (OOF AUC = {pooled_auc:.3f})")
                        ax.plot([0, 1], [0, 1], "k--", label="No-discrimination reference")
                        ax.set_xlabel("False positive rate")
                        ax.set_ylabel("True positive rate")
                        ax.set_title("5-fold out-of-fold ROC comparison")
                        ax.legend(loc="lower right")
                        st.pyplot(fig)
                        plt.close(fig)
                        st.caption("The displayed ROC-AUC is calculated from pooled out-of-fold probabilities. The table separately reports the mean and standard deviation of fold-level ROC-AUC.")

                    st.divider()
                    st.header("Advanced SHAP explainability")
                    st.caption("Beeswarm and dependence plots explain model behavior, not medical causation.")
                    if st.button("Generate SHAP beeswarm and dependence plots", key="generate_advanced_shap"):
                        try:
                            with st.spinner("Calculating SHAP explanations..."):
                                explain_sample = X_test_imp.iloc[:min(100, len(X_test_imp))].copy()
                                shap_explainer = shap.TreeExplainer(selected_model)
                                raw_shap = shap_explainer.shap_values(explain_sample)
                                shap_matrix = normalize_binary_shap_values(raw_shap)
                                if shap_matrix.shape != explain_sample.shape:
                                    raise ValueError(f"Unexpected SHAP shape {shap_matrix.shape}; expected {explain_sample.shape}.")
                                st.session_state["diabetes_shap_matrix"] = shap_matrix
                                st.session_state["diabetes_shap_features"] = explain_sample
                            st.success("Advanced SHAP values generated.")
                        except Exception as exc:
                            st.error(f"Advanced SHAP generation failed: {exc}")

                    if "diabetes_shap_matrix" in st.session_state:
                        saved_shap = st.session_state["diabetes_shap_matrix"]
                        saved_features = st.session_state["diabetes_shap_features"]
                        st.subheader("SHAP beeswarm summary")
                        fig, ax = plt.subplots(figsize=(10, 6))
                        shap.summary_plot(saved_shap, saved_features, show=False, max_display=12)
                        st.pyplot(plt.gcf(), clear_figure=True)
                        plt.close("all")

                        st.subheader("SHAP dependence plot")
                        dependence_feature = st.selectbox(
                            "Choose a feature to inspect",
                            options=list(saved_features.columns),
                            key="shap_dependence_feature"
                        )
                        fig, ax = plt.subplots(figsize=(8, 5))
                        shap.dependence_plot(
                            dependence_feature, saved_shap, saved_features,
                            interaction_index="auto", show=False, ax=ax
                        )
                        ax.set_title(f"SHAP dependence: {dependence_feature}")
                        st.pyplot(fig)
                        plt.close(fig)

                    st.subheader("Research prediction demo")
                    st.caption("Enter feature values to see the selected model's output. This is a demonstration only, not a diagnosis or treatment recommendation.")
                    defaults = diabetes.drop(columns=[target]).median(numeric_only=True)
                    values = {}
                    input_cols = st.columns(2)
                    for i, col in enumerate(st.session_state["diabetes_columns"]):
                        default = float(defaults[col]) if pd.notna(defaults[col]) else 0.0
                        values[col] = input_cols[i % 2].number_input(col, value=default, key=f"predict_{col}")
                    if st.button("Run research prediction", key="run_diabetes_prediction"):
                        sample = pd.DataFrame([values], columns=st.session_state["diabetes_columns"])
                        for col in st.session_state["diabetes_zero_missing"]:
                            if sample.loc[0, col] == 0:
                                sample.loc[0, col] = np.nan
                        sample_imp = st.session_state["diabetes_imputer"].transform(sample)
                        prediction = selected_model.predict(sample_imp)[0]
                        probability = selected_model.predict_proba(sample_imp)[0]
                        st.write(f"Model output class: **{int(np.asarray(prediction).reshape(-1)[0])}**")
                        st.write({str(cls): float(prob) for cls, prob in zip(selected_model.classes_, probability)})
                        st.warning("Do not use this output to make healthcare decisions.")

with tabs[3]:
    st.header("COVID-19 country comparison")
    if covid is None:
        st.info("Upload the country-wise COVID-19 CSV in the sidebar.")
    else:
        country_col = "Country/Region"
        if country_col not in covid.columns:
            st.error(f"Expected column '{country_col}' was not found.")
        else:
            metric = st.selectbox(
                "Choose comparison metric",
                [c for c in ["Confirmed", "Deaths", "Recovered", "Active", "Deaths / 100 Cases", "Recovered / 100 Cases"] if c in covid.columns]
            )
            covid[metric] = clean_numeric(covid[metric])
            top = covid[[country_col, metric]].dropna().sort_values(metric, ascending=False).head(15)
            st.dataframe(top, use_container_width=True)
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.barh(top[country_col][::-1], top[metric][::-1])
            ax.set_xlabel(metric)
            ax.set_title(f"Top 15 countries by {metric}")
            st.pyplot(fig)
            st.caption("This is a country-level snapshot dataset, not a current live COVID-19 feed. Counts are affected by population size and reporting practices.")

with tabs[4]:
    st.header("Tuberculosis incidence trends")
    if tb is None:
        st.info("Upload the tuberculosis CSV in the sidebar.")
    else:
        value_col = "Estimated incidence of all forms of tuberculosis"
        if not {"Entity", "Year", value_col}.issubset(tb.columns):
            st.error("Expected Entity, Year and tuberculosis incidence columns were not all found.")
        else:
            tb_view = tb.copy()
            tb_view["Year"] = clean_numeric(tb_view["Year"])
            raw = tb_view[value_col].astype(str).str.strip()
            # Parse ordinary numeric strings only. Multiple-dot strings are ambiguous
            # (e.g. '13.294.353') and are intentionally not guessed.
            tb_view["Incidence_numeric"] = pd.to_numeric(raw, errors="coerce")
            ambiguous = raw.str.count(r"\.") > 1
            st.metric("Rows with ambiguous multi-dot values", int(ambiguous.sum()))
            if ambiguous.any():
                st.warning("Some values contain multiple decimal points. They are left unparsed rather than guessed. Check the original Kaggle source's number format before using them.")
                st.dataframe(tb_view.loc[ambiguous, ["Entity", "Year", value_col]].head(15), use_container_width=True)
            entities = sorted(tb_view["Entity"].dropna().astype(str).unique())
            preferred = "World" if "World" in entities else entities[0]
            entity = st.selectbox("Choose country or aggregate", entities, index=entities.index(preferred))
            subset = tb_view[tb_view["Entity"].astype(str).eq(entity)].dropna(subset=["Year", "Incidence_numeric"]).sort_values("Year")
            if subset.empty:
                st.info("No safely parsed numeric values are available for this selection.")
            else:
                st.line_chart(subset.set_index("Year")["Incidence_numeric"])
                st.dataframe(subset[["Year", value_col, "Incidence_numeric"]], use_container_width=True)
                st.caption("Only unambiguous numeric values are plotted. Confirm the source units and formatting before interpreting the magnitude.")

with tabs[5]:
    st.header("Data quality and limitations")
    for name, frame in [
        ("Annual deaths", deaths),
        ("Diabetes", diabetes),
        ("COVID-19", covid),
        ("Tuberculosis", tb)
    ]:
        if frame is not None:
            show_dataset_status(name, frame)
    st.markdown("""
    **Important methodological limitations**
    - The four datasets describe different populations, time periods and outcomes; do not merge them row-by-row.
    - Death counts are not disease prevalence rates. Population denominators are needed for comparable mortality rates.
    - The diabetes dataset supports a binary classification exercise using its `Outcome` label, but it is not a representative clinical dataset.
    - COVID-19 values are a historical snapshot, not live data.
    - Ambiguous tuberculosis values are not silently converted. Verify the source formatting and units first.
    - A model trained on these data is an educational research prototype, not a validated clinical tool.
    """)
