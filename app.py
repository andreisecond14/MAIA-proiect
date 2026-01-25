import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# IMPORTURI NECESARE PENTRU ML
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif, f_regression

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix,
    mean_absolute_error, mean_squared_error, r2_score
)

st.set_page_config(page_title="eda + ml streamlit", layout="wide")

st.title("proiect EDA + Machine Learning")
st.markdown("""
Aceasta aplicatie permite utilizatorului sa incarce un fisier CSV sau Excel, sa exploreze datele,
sa filtreze, sa vizualizeze statistici descriptive si sa antreneze modele de machine learning.
""")

# -------------------------
# INCARCARE FISIER
# -------------------------
uploaded_file = st.file_uploader(
    "Incarca fisier CSV sau Excel",
    type=["csv", "xlsx"]
)

df = None

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("Fisier incarcat cu succes")
        st.subheader("Primele 10 randuri din dataset")
        st.markdown("Afisam primele 10 randuri pentru a vedea structura datelor.")
        st.dataframe(df.head(10))
    except:
        st.error("Eroare la citirea fisierului")

# -------------------------
# TOT CE URMEAZA DOAR DACA FISIERUL A FOST INCARCAT
# -------------------------
if df is not None:

    # -------------------------
    # EDA - INFORMATII GENERALE
    # -------------------------
    st.header("Informatii generale despre dataset")
    st.markdown("""
    Numarul de randuri, coloane, tipurile de date si valorile lipsa.
    Valorile lipsa pot influenta analizele ulterioare.
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"Numar randuri: {df.shape[0]}")
        st.write(f"Numar coloane: {df.shape[1]}")
    with col2:
        st.subheader("Tipuri de date")
        st.dataframe(df.dtypes.astype(str))

    missing_values = df.isnull().sum()
    missing_percent = (missing_values / len(df)) * 100
    missing_df = pd.DataFrame({
        "Valori lipsa": missing_values,
        "Procent valori lipsa": missing_percent
    })
    st.subheader("Valori lipsa per coloana")
    st.dataframe(missing_df)

    fig, ax = plt.subplots()
    missing_percent.plot(kind="bar", ax=ax)
    ax.set_ylabel("Procent (%)")
    ax.set_xlabel("Coloane")
    st.pyplot(fig)

    st.subheader("Statistici descriptive pentru coloane numerice")
    st.dataframe(df.describe())

    # -------------------------
    # EDA - FILTRARE
    # -------------------------
    st.header("Filtrare date")
    filtered_df = df.copy()

    numeric_cols = filtered_df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = filtered_df.select_dtypes(exclude=np.number).columns.tolist()

    st.subheader("Filtrare coloane numerice")
    for col in numeric_cols:
        min_val = float(filtered_df[col].min())
        max_val = float(filtered_df[col].max())
        selected_range = st.slider(f"{col}", min_val, max_val, (min_val, max_val))
        filtered_df = filtered_df[
            (filtered_df[col] >= selected_range[0]) & 
            (filtered_df[col] <= selected_range[1])
        ]

    st.subheader("Filtrare coloane categorice")
    for col in categorical_cols:
        unique_vals = filtered_df[col].dropna().unique().tolist()
        selected_vals = st.multiselect(f"{col}", unique_vals)
        if selected_vals:
            filtered_df = filtered_df[filtered_df[col].isin(selected_vals)]

    st.write(f"Randuri inainte filtrare: {df.shape[0]}")
    st.write(f"Randuri dupa filtrare: {filtered_df.shape[0]}")
    st.dataframe(filtered_df)

    # -------------------------
    # EDA - ANALIZA NUMERICA
    # -------------------------
    st.header("Analiza coloana numerica")
    if numeric_cols:
        num_col = st.selectbox("Selecteaza coloana numerica", numeric_cols)
        bins = st.slider("Numar de bins pentru histograma", 10, 100, 30)

        fig, ax = plt.subplots()
        ax.hist(filtered_df[num_col].dropna(), bins=bins)
        ax.set_title("Histogram")
        st.pyplot(fig)

        fig, ax = plt.subplots()
        sns.boxplot(x=filtered_df[num_col], ax=ax)
        ax.set_title("Box plot")
        st.pyplot(fig)

        st.subheader("Statistici")
        st.write(f"Media: {filtered_df[num_col].mean()}")
        st.write(f"Mediana: {filtered_df[num_col].median()}")
        st.write(f"Deviatie standard: {filtered_df[num_col].std()}")

    # -------------------------
    # EDA - ANALIZA CATEGORICA
    # -------------------------
    st.header("Analiza coloana categorica")
    if categorical_cols:
        cat_col = st.selectbox("Selecteaza coloana categorica", categorical_cols)
        freq = filtered_df[cat_col].value_counts()
        freq_percent = filtered_df[cat_col].value_counts(normalize=True) * 100
        freq_df = pd.DataFrame({"Frecventa": freq, "Procent (%)": freq_percent})
        st.dataframe(freq_df)

        fig, ax = plt.subplots()
        freq.plot(kind="bar", ax=ax)
        ax.set_title("Count plot")
        st.pyplot(fig)

    # -------------------------
    # EDA - CORELATII SI OUTLIERI
    # -------------------------
    st.header("Corelatii si outlieri")
    if len(numeric_cols) >= 2:
        corr = filtered_df[numeric_cols].corr()
        fig, ax = plt.subplots(figsize=(10,6))
        sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
        ax.set_title("Matrice de corelatie")
        st.pyplot(fig)

        x_var = st.selectbox("Selecteaza variabila X", numeric_cols)
        y_var = st.selectbox("Selecteaza variabila Y", numeric_cols)

        fig, ax = plt.subplots()
        ax.scatter(filtered_df[x_var], filtered_df[y_var])
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        st.pyplot(fig)

        pearson = filtered_df[[x_var, y_var]].corr().iloc[0,1]
        st.write(f"Coeficient corelatie Pearson: {pearson}")

    st.subheader("Detectie outlieri folosind IQR")
    for col in numeric_cols:
        q1 = filtered_df[col].quantile(0.25)
        q3 = filtered_df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5*iqr
        upper = q3 + 1.5*iqr
        outliers = filtered_df[(filtered_df[col] < lower) | (filtered_df[col] > upper)]
        procent = (len(outliers)/len(filtered_df))*100 if len(filtered_df)>0 else 0
        st.write(f"{col}: {len(outliers)} outlieri ({procent:.2f}%)")

    # -------------------------
    # MODUL MACHINE LEARNING
    # -------------------------
    st.divider()
    st.title("Modul Machine Learning")

    st.header("Problem setup")
    all_columns = df.columns.tolist()
    target_col = st.selectbox("Selecteaza coloana target", all_columns)
    feature_cols = st.multiselect(
        "Selecteaza feature-urile (daca nu alegi nimic se folosesc toate fara target)",
        [c for c in all_columns if c != target_col]
    )
    if not feature_cols:
        feature_cols = [c for c in all_columns if c != target_col]

    X = df[feature_cols]
    y = df[target_col]

    problem_type = st.radio("Tip problema de invatare", ["clasificare", "regresie"])

    st.header("Preprocesare date")
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    impute_method = st.selectbox("Metoda imputare valori lipsa", ["mean","median","most_frequent"])
    scaling_method = st.selectbox("Metoda scalare variabile numerice", ["standard","minmax","fara"])
    use_feature_selection = st.checkbox("Folosește selectie automata de features (SelectKBest)")
    if use_feature_selection:
        k_features = st.slider("Numar de features selectate",1,max(1,len(numeric_cols)),min(5,max(1,len(numeric_cols))))

    if scaling_method=="standard":
        scaler = StandardScaler()
    elif scaling_method=="minmax":
        scaler = MinMaxScaler()
    else:
        scaler = "passthrough"

    numeric_pipeline = Pipeline([("imputer",SimpleImputer(strategy=impute_method)),
                                 ("scaler",scaler)])
    categorical_pipeline = Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                                     ("encoder",OneHotEncoder(handle_unknown="ignore"))])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categoric", categorical_pipeline, categorical_cols)
    ])

    st.header("Train/Test Split")
    test_size = st.slider("Procent date pentru test",0.1,0.4,0.2)
    random_state = st.number_input("Random state", value=42, step=1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    st.header("Modele machine learning")
    selected_models = st.multiselect("Selecteaza algoritmi", ["logistic regression","random forest","svm"])
    train_button = st.button("Antreneaza si evalueaza modelele")
    results = []

    if train_button:
        for model_name in selected_models:
            if problem_type=="clasificare":
                if model_name=="logistic regression":
                    model = LogisticRegression(max_iter=1000)
                elif model_name=="random forest":
                    n_estimators = st.slider("n_estimators random forest",50,300,100)
                    max_depth = st.slider("max_depth random forest",2,20,10)
                    model = RandomForestClassifier(n_estimators=n_estimators,max_depth=max_depth,random_state=random_state)
                elif model_name=="svm":
                    C_value = st.slider("Parametru C SVM",0.1,10.0,1.0)
                    model = SVC(C=C_value,probability=True)
            else:
                if model_name=="random forest":
                    model = RandomForestRegressor(n_estimators=100,random_state=random_state)
                else:
                    model = LinearRegression()

            steps = [("preprocesare", preprocessor)]
            if use_feature_selection:
                score_func = f_classif if problem_type=="clasificare" else f_regression
                steps.append(("selectie_features",SelectKBest(score_func=score_func,k=k_features)))
            steps.append(("model",model))
            pipeline = Pipeline(steps)

            pipeline.fit(X_train,y_train)
            y_pred = pipeline.predict(X_test)

            if problem_type=="clasificare":
                acc = accuracy_score(y_test,y_pred)
                prec = precision_score(y_test,y_pred,average="weighted")
                rec = recall_score(y_test,y_pred,average="weighted")
                f1 = f1_score(y_test,y_pred,average="weighted")
                results.append({"model":model_name,"accuracy":acc,"precision":prec,"recall":rec,"f1":f1})

                st.subheader(f"Confusion matrix - {model_name}")
                cm = confusion_matrix(y_test,y_pred)
                fig, ax = plt.subplots()
                sns.heatmap(cm,annot=True,fmt="d",ax=ax)
                st.pyplot(fig)
            else:
                mae = mean_absolute_error(y_test,y_pred)
                rmse = mean_squared_error(y_test,y_pred,squared=False)
                r2 = r2_score(y_test,y_pred)
                results.append({"model":model_name,"mae":mae,"rmse":rmse,"r2":r2})

        if results:
            st.header("Comparatie modele")
            results_df = pd.DataFrame(results)
            st.dataframe(results_df)
            metric_choice = st.selectbox("Selecteaza metrica pentru alegerea celui mai bun model",results_df.columns[1:])
            best_model = results_df.sort_values(metric_choice,ascending=(metric_choice!="r2")).iloc[0]
            st.success(f"Cel mai bun model conform metricii selectate este: {best_model['model']}")
