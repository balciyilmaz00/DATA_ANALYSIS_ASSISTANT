import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

st.title("Veri Analiz Asistanı")
dosya = st.file_uploader("CSV veya Excel yükle", type=["csv", "xlsx"])
if not dosya:
    st.stop()

if dosya.name.lower().endswith(".csv"):
    df = pd.read_csv(dosya, sep=None, engine="python")
else:
    df = pd.read_excel(dosya)

st.dataframe(df.head())
st.write("Satır, sütun:", df.shape)
st.write("Eksik veri:", df.isna().sum())
st.write("Tekrarlanan kayıt:", int(df.duplicated().sum()))
st.write(df.describe())
df = df.drop_duplicates()

sayisal = df.select_dtypes("number").columns
if len(sayisal) > 0:
    sutun = st.selectbox("Histogram sütunu", sayisal)
    fig, ax = plt.subplots()
    df[sutun].hist(ax=ax)
    st.pyplot(fig)
st.subheader("Grafikler")
kategorik = [c for c in df.columns if c not in sayisal]

if kategorik:
    kat_sutun = st.selectbox("Kategori sütunu", kategorik)
    sayim = df[kat_sutun].value_counts().head(10)

    st.write("Çubuk grafik (kayıt sayısı)")
    st.bar_chart(sayim)

    st.write("Pasta grafik (en sık 10 değerin dağılımı)")
    fig, ax = plt.subplots()
    ax.pie(sayim, labels=sayim.index.astype(str), autopct="%1.1f%%")
    st.pyplot(fig)

if len(sayisal) >= 2:
    st.write("Dağılım grafiği")
    x_sutun = st.selectbox("X ekseni", sayisal)
    y_sutun = st.selectbox("Y ekseni", sayisal, index=1)
    fig, ax = plt.subplots()
    ax.scatter(df[x_sutun], df[y_sutun], alpha=0.5)
    ax.set_xlabel(x_sutun)
    ax.set_ylabel(y_sutun)
    st.pyplot(fig)

    st.write("Korelasyon matrisi")
    st.dataframe(df[sayisal].corr().round(2))
hedef = st.selectbox("Hedef sütun", df.columns)
if st.button("Modeli eğit"):
    veri = df.dropna(subset=[hedef])
    if len(veri) < 30:
        st.error("En az 30 satır gerekli.")
        st.stop()

    X = veri.drop(columns=[hedef]).select_dtypes(exclude=["datetime"])
    y = veri[hedef]
    num = X.select_dtypes("number").columns.tolist()
    kat = [c for c in X.columns if c not in num]
    X[kat] = X[kat].fillna("Bilinmiyor").astype(str)

    sinif = not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 10
    if sinif:
        y = y.astype(str)
        model, temel = RandomForestClassifier(random_state=42), DummyClassifier()
        olcut, ad = accuracy_score, "Doğruluk (yüksek iyi)"
    else:
        model, temel = RandomForestRegressor(random_state=42), DummyRegressor()
        olcut, ad = mean_absolute_error, "Ortalama hata (düşük iyi)"

    hazirla = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("kat", OneHotEncoder(handle_unknown="ignore"), kat),
    ])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = make_pipeline(hazirla, model).fit(X_tr, y_tr)
    tahmin = pipe.predict(X_te)
    temel.fit(X_tr, y_tr)

    st.metric(f"Model: {ad}", round(olcut(y_te, tahmin), 3))
    st.metric("Basit yöntem", round(olcut(y_te, temel.predict(X_te)), 3))
    sonuc = pd.DataFrame({"Gerçek": y_te, "Tahmin": tahmin})
    st.dataframe(sonuc)
    st.download_button("Sonuçları indir", sonuc.to_csv(index=False), "tahminler.csv")
    import io
    from matplotlib.backends.backend_pdf import PdfPages

    tampon = io.BytesIO()
    with PdfPages(tampon) as pdf:
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis("off")
        metin = "\n".join([
            "Veri Analiz Raporu",
            "",
            f"Dosya: {dosya.name}",
            f"Satır: {df.shape[0]}   Sütun: {df.shape[1]}",
            f"Hedef sütun: {hedef}",
            "",
            f"Model - {ad}: {olcut(y_te, tahmin):.3f}",
            f"Basit yöntem: {olcut(y_te, temel.predict(X_te)):.3f}",
        ])
        ax.text(0, 1, metin, va="top", fontsize=13)
        pdf.savefig(fig)
        plt.close(fig)

        for s in sayisal:
            fig, ax = plt.subplots()
            df[s].hist(ax=ax)
            ax.set_title(s)
            pdf.savefig(fig)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis("off")
        ax.set_title("İlk 20 tahmin")
        ax.table(cellText=sonuc.head(20).values, colLabels=sonuc.columns, loc="upper center")
        pdf.savefig(fig)
        plt.close(fig)

    st.download_button("PDF raporu indir", tampon.getvalue(), "rapor.pdf",
                       "application/pdf", on_click="ignore")