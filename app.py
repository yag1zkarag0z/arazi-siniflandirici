from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from model import SINIFLAR, UploadModel, goruntuyu_hazirla, modeli_yukle, olcekle, sinif_skorlari

st.set_page_config(page_title="Uydu görüntüsü sınıflandırma", layout="wide")
st.html(Path(__file__).with_name("stil.css"))


@st.cache_resource
def uygulamayi_yukle():
    torch.set_num_threads(2)
    model, rapor, ornekler = modeli_yukle()
    return UploadModel(model, rapor.get("upload", {}).get("domain")).eval(), rapor, ornekler


def sayi(deger: float) -> str:
    return f"{deger:,}".replace(",", ".")


def yuzde(deger: float) -> str:
    return f"%{100 * deger:.1f}".replace(".", ",")


def matris_grafigi(matris: list[list[int]]):
    adlar = list(SINIFLAR.values())
    oranlar = np.asarray(matris) / np.asarray(matris).sum(axis=1, keepdims=True)
    hucreler = pd.DataFrame([
        {"gercek": gercek, "tahmin": tahmin, "adet": matris[i][j], "oran": oranlar[i, j]}
        for i, gercek in enumerate(adlar) for j, tahmin in enumerate(adlar)
    ])
    return alt.Chart(hucreler).mark_rect(stroke="#f8faf8", strokeWidth=1).encode(
        x=alt.X("tahmin:N", title="Modelin tahmini", sort=adlar, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("gercek:N", title="Gerçek sınıf", sort=adlar),
        color=alt.Color("oran:Q", title="Sınıf içindeki pay", scale=alt.Scale(scheme="tealblues", domain=[0, 1]),
                        legend=alt.Legend(orient="bottom", format=".0%")),
        tooltip=[alt.Tooltip("gercek:N", title="Gerçek sınıf"), alt.Tooltip("tahmin:N", title="Tahmin"),
                 alt.Tooltip("adet:Q", title="Görüntü"), alt.Tooltip("oran:Q", title="Pay", format=".1%")],
    ).properties(height=360).configure_view(stroke=None)


def kayip_grafigi(gecmis: list[dict]):
    veri = pd.DataFrame(gecmis).rename(columns={"train_loss": "Eğitim", "val_loss": "Doğrulama"})
    veri = veri.melt(id_vars="epoch", value_vars=["Eğitim", "Doğrulama"], var_name="bolum", value_name="kayip")
    return alt.Chart(veri).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X("epoch:O", title="Eğitim turu"),
        y=alt.Y("kayip:Q", title="Cross-entropy kaybı"),
        color=alt.Color("bolum:N", title=None, scale=alt.Scale(domain=["Eğitim", "Doğrulama"], range=["#14675e", "#a7563b"]),
                        legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("epoch:O", title="Tur"), alt.Tooltip("bolum:N", title="Bölüm"),
                 alt.Tooltip("kayip:Q", title="Kayıp", format=".3f")],
    ).properties(height=235).configure_view(stroke=None)


st.html("""
<header class="sayfa-basligi">
  <h1>Uydu görüntüsü sınıflandırma</h1>
  <p>Bir Sentinel-2 kesiti seç, modelin arazi tahminini ve yanıldığı örnekleri incele.</p>
</header>
""")

try:
    model, rapor, ornekler = uygulamayi_yukle()
except FileNotFoundError:
    st.error("Model dosyası bulunamadı. EuroSAT arşiviyle egit.py çalıştırılınca demo açılacak.")
    st.stop()

siniflar = list(SINIFLAR)
test = rapor["test"]
yukleme = rapor.get("upload", {})
dene, sonuclar = st.tabs(["Modeli dene", "Test sonuçları"])

with dene:
    kaynak = st.radio("Görüntü kaynağı", ["Doğru tahminler", "Yanlış tahminler", "Görüntü yükle"], horizontal=True)
    goruntu, gercek_sinif, kimlik = None, None, None
    if kaynak == "Görüntü yükle":
        dosya = st.file_uploader("RGB uydu görüntüsü", type=["jpg", "jpeg", "png"], max_upload_size=5)
        if dosya is not None:
            try:
                with Image.open(dosya) as yuklenen:
                    if yuklenen.width * yuklenen.height > 16_000_000:
                        st.error("En fazla 16 megapiksellik bir görüntü yükle.")
                    else:
                        goruntu = goruntuyu_hazirla(yuklenen)
            except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
                st.error("Bu görüntü okunamadı. Geçerli bir JPEG veya PNG yükle.")
        st.caption("Model 64 × 64 EuroSAT kesitleriyle eğitildi. Yüklenen görüntünün ortasından kare bir kesit alınır.")
    else:
        dogru_mu = kaynak == "Doğru tahminler"
        havuz = [ornek for ornek in ornekler if (ornek["label"] == ornek["prediction"]) == dogru_mu]
        if havuz:
            etiketler = [f"{SINIFLAR[siniflar[ornek['label']]]} · {ornek['tile']}" for ornek in havuz]
            secim = st.selectbox("Test görüntüsü", range(len(havuz)), format_func=etiketler.__getitem__)
            ornek = havuz[secim]
            goruntu = ornek["image"]
            gercek_sinif = siniflar[ornek["label"]]
            kimlik = ornek["tile"]
        else:
            st.info("Bu grupta gösterilecek örnek yok.")

    if goruntu is not None:
        with st.container(key="tahmin_paneli", border=True):
            gorsel, tahmin = st.columns([1, 1.55], gap="large")
            with gorsel:
                st.subheader("Modelin gördüğü kesit")
                st.image(goruntu.permute(1, 2, 0).numpy(), width=300, caption=kimlik or "64 × 64 RGB")
            with tahmin:
                with torch.inference_mode():
                    cikti = model(olcekle(goruntu).unsqueeze(0))
                alan = yukleme.get("domain")
                logits, uydu_skoru = cikti if alan else (cikti, None)
                if kaynak == "Görüntü yükle" and alan and uydu_skoru.item() < alan["min_logit"]:
                    st.warning("Bu görüntü uydu kesitine yeterince benzemiyor. Üstten çekilmiş bir uydu kesiti dene.")
                else:
                    skorlar = sinif_skorlari(logits, yukleme.get("temperature", 1.0))
                    if skorlar[0][1] < yukleme.get("min_score", 0.0):
                        st.subheader("Belirsiz sonuç")
                    else:
                        st.subheader(SINIFLAR[skorlar[0][0]])
                    if gercek_sinif is not None:
                        st.caption(f"Gerçek sınıf · {SINIFLAR[gercek_sinif]}")
                    st.write("Modelin en yüksek üç skoru")
                    for sinif, skor in skorlar:
                        st.progress(skor, text=f"{SINIFLAR[sinif]} · {yuzde(skor)}")

with sonuclar:
    st.header("Coğrafi test seti")
    st.caption(f"Eğitim {sayi(rapor['split_sizes']['train'])} · Doğrulama {sayi(rapor['split_sizes']['val'])} · Test {sayi(rapor['split_sizes']['test'])}")
    mod, dengeli, referans = st.columns(3)
    mod.metric("Model doğruluğu", yuzde(test["accuracy"]))
    dengeli.metric("Macro F1", f"{test['macro_f1']:.3f}".replace(".", ","))
    referans.metric("Çoğunluk referansı", yuzde(test["majority_accuracy"]))

    st.subheader("Model hangi sınıfları karıştırdı?")
    st.caption("Her satır, gerçek bir sınıftaki görüntülerin model tahminlerine nasıl dağıldığını gösterir.")
    st.altair_chart(matris_grafigi(test["confusion_matrix"]), width="stretch", theme=None)

    st.subheader("Eğitim kaybı")
    st.altair_chart(kayip_grafigi(rapor["history"]), width="stretch", theme=None)
    st.caption(f"Kullanılan ağırlıklar, doğrulama macro F1’ı en yüksek olan {rapor['best_epoch']}. tura ait.")

    with st.expander("Veri ve test yöntemi"):
        st.markdown(
            "[EuroSAT RGB](https://zenodo.org/records/7711810) 10 arazi sınıfından oluşuyor. "
            "Kesitleri boylama göre batıdan doğuya sıralayıp eğitim, doğrulama ve test için üç aralığa ayırdık. "
            "Koordinatlar bölme için kullanıldı. Modelin girdisi 64 × 64 RGB görüntü."
        )
