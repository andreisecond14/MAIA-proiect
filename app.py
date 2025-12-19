import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="eda streamlit", layout="wide")

st.title("proiect eda")
st.markdown("""
Aceasta aplicatie permite utilizatorului sa incarce un fisier CSV sau Excel si
sa exploreze datele prin filtrare, statistici descriptive si vizualizari grafice.
Obiectivul este sa intelegem structura datelor, tipurile de variabile,
valori lipsa, distributia valorilor si eventuale anomalii (outlieri).
""")

uploaded_file = st.file_uploader(
    "incarca fisier csv sau excel",
    type=["csv", "xlsx"]
)

df = None

if uploaded_file is not None:
    try:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("fisier incarcat cu succes")
        st.subheader("primele 10 randuri din dataset")
        st.markdown("""
        Afisam primele 10 randuri pentru a vedea coloanele, tipurile de date si
        valori posibile. Acest pas ajuta la intelegerea initiala a structurii datelor.
        """)
        st.dataframe(df.head(10))
    except:
        st.error("eroare la citirea fisierului")

if df is not None:

    st.header("informatii generale despre dataset")
    st.markdown("""
    In aceasta sectiune se afiseaza numarul de randuri si coloane,
    tipurile de date pentru fiecare coloana si eventuale valori lipsa.
    Valorile lipsa pot influenta analizele ulterioare, de aceea trebuie identificate.
    """)

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"numar randuri: {df.shape[0]}")
        st.write(f"numar coloane: {df.shape[1]}")
    with col2:
        st.subheader("tipuri de date")
        st.dataframe(df.dtypes.astype(str))

    missing_values = df.isnull().sum()
    missing_percent = (missing_values / len(df)) * 100
    missing_df = pd.DataFrame({
        "valori lipsa": missing_values,
        "procent valori lipsa": missing_percent
    })
    st.subheader("valori lipsa per coloana")
    st.markdown("""
    Graficul si tabelul de valori lipsa ajuta sa vedem rapid care coloane
    contin date incomplete si cat de mult lipsesc din totalul datasetului.
    """)
    st.dataframe(missing_df)

    fig, ax = plt.subplots()
    missing_percent.plot(kind="bar", ax=ax)
    ax.set_ylabel("procent (%)")
    ax.set_xlabel("coloane")
    st.pyplot(fig)

    st.subheader("statistici descriptive pentru coloane numerice")
    st.markdown("""
    Statistici descriptive (mean, median, std, min, max, quartile) permit
    intelegerea distributiei valorilor numerice, dispersia acestora si
    identificarea valorilor extreme.
    """)
    st.dataframe(df.describe())

    st.header("filtrare date")
    filtered_df = df.copy()

    numeric_cols = filtered_df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = filtered_df.select_dtypes(exclude=np.number).columns.tolist()

    st.subheader("filtrare coloane numerice")
    st.markdown("""
    Folosind slide-uri putem selecta intervale pentru coloanele numerice.
    Aceasta permite filtrarea datasetului pentru a analiza subseturi relevante.
    """)
    for col in numeric_cols:
        min_val = float(filtered_df[col].min())
        max_val = float(filtered_df[col].max())
        selected_range = st.slider(f"{col}", min_val, max_val, (min_val, max_val))
        filtered_df = filtered_df[
            (filtered_df[col] >= selected_range[0]) & 
            (filtered_df[col] <= selected_range[1])
        ]

    st.subheader("filtrare coloane categorice")
    st.markdown("""
    Folosind multiselect putem alege valori specifice pentru coloanele categorice.
    Aceasta ne ajuta sa analizam doar anumite grupuri din date.
    """)
    for col in categorical_cols:
        unique_vals = filtered_df[col].dropna().unique().tolist()
        selected_vals = st.multiselect(f"{col}", unique_vals)
        if selected_vals:
            filtered_df = filtered_df[filtered_df[col].isin(selected_vals)]

    st.write(f"randuri inainte filtrare: {df.shape[0]}")
    st.write(f"randuri dupa filtrare: {filtered_df.shape[0]}")
    st.dataframe(filtered_df)

    st.header("analiza coloana numerica")
    st.markdown("""
    Analiza numerica include histogram, boxplot si statistici
    precum media, mediana si deviatie standard. Histogram arata
    distributia frecventei valorilor, iar boxplot-ul arata dispersia si
    potentialii outlieri.
    """)
    if numeric_cols:
        num_col = st.selectbox("selecteaza coloana numerica", numeric_cols)
        bins = st.slider("numar de bins pentru histograma", 10, 100, 30)

        fig, ax = plt.subplots()
        ax.hist(filtered_df[num_col].dropna(), bins=bins)
        ax.set_title("histograma")
        st.pyplot(fig)

        fig, ax = plt.subplots()
        sns.boxplot(x=filtered_df[num_col], ax=ax)
        ax.set_title("box plot")
        st.pyplot(fig)

        st.subheader("statistici")
        st.write(f"media: {filtered_df[num_col].mean()}")
        st.write(f"mediana: {filtered_df[num_col].median()}")
        st.write(f"deviatie standard: {filtered_df[num_col].std()}")

    st.header("analiza coloana categorica")
    st.markdown("""
    Analiza categorica arata frecventa fiecarui tip de valoare.
    Tabelul prezinta atat frecventa absoluta cat si procentual.
    Graficul de tip bar chart permite vizualizarea rapida a distributiei.
    """)
    if categorical_cols:
        cat_col = st.selectbox("selecteaza coloana categorica", categorical_cols)
        freq = filtered_df[cat_col].value_counts()
        freq_percent = filtered_df[cat_col].value_counts(normalize=True) * 100
        freq_df = pd.DataFrame({"frecventa": freq, "procent (%)": freq_percent})
        st.dataframe(freq_df)

        fig, ax = plt.subplots()
        freq.plot(kind="bar", ax=ax)
        ax.set_title("count plot")
        st.pyplot(fig)

    st.header("corelatii si outlieri")
    st.markdown("""
    Matricea de corelatie arata cat de puternic sunt corelate valorile numerice.
    Coeficientul Pearson variaza intre -1 si 1:
    - 1: corelatie pozitiva perfecta
    - -1: corelatie negativa perfecta
    - 0: fara corelatie liniara
    Scatter plot permite vizualizarea relatiei dintre doua variabile.
    Detectia outlierilor folosind IQR identifica valorile care se afla mult
    peste sau sub quartile (Q1-1.5*IQR, Q3+1.5*IQR).
    """)
    if len(numeric_cols) >= 2:
        corr = filtered_df[numeric_cols].corr()
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
        ax.set_title("matrice de corelatie")
        st.pyplot(fig)

        x_var = st.selectbox("selecteaza variabila X", numeric_cols)
        y_var = st.selectbox("selecteaza variabila Y", numeric_cols)

        fig, ax = plt.subplots()
        ax.scatter(filtered_df[x_var], filtered_df[y_var])
        ax.set_xlabel(x_var)
        ax.set_ylabel(y_var)
        st.pyplot(fig)

        pearson = filtered_df[[x_var, y_var]].corr().iloc[0, 1]
        st.write(f"coeficient corelatie pearson: {pearson}")

    st.subheader("detectie outlieri folosind IQR")
    for col in numeric_cols:
        q1 = filtered_df[col].quantile(0.25)
        q3 = filtered_df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = filtered_df[(filtered_df[col] < lower) | (filtered_df[col] > upper)]
        procent = (len(outliers) / len(filtered_df)) * 100 if len(filtered_df) > 0 else 0
        st.write(f"{col}: {len(outliers)} outlieri ({procent:.2f}%)")
