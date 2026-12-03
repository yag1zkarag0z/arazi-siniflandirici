from hashlib import sha256
import json
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

from model import BOYUT, KLASOR, SINIFLAR, UploadModel, modeli_yukle, olcekle


def web_modelini_aktar() -> None:
    torch.set_num_threads(2)
    model, rapor, ornekler = modeli_yukle()
    upload = rapor.get("upload", {})
    domain = upload.get("domain")
    model = UploadModel(model, domain).eval()
    web = KLASOR / "web"
    varliklar = web / "public" / "model"
    varliklar.mkdir(parents=True, exist_ok=True)
    (web / "src").mkdir(exist_ok=True)

    model_yolu = varliklar / "eurosat.onnx"
    output_names = ["logits", "domain_logit"] if domain else ["logits"]
    torch.onnx.export(
        model, (torch.zeros(1, 3, BOYUT, BOYUT),), model_yolu,
        input_names=["image"], output_names=output_names, opset_version=17, dynamo=False,
    )
    onnx.checker.check_model(model_yolu)
    oturum = ort.InferenceSession(str(model_yolu), providers=["CPUExecutionProvider"])

    en_buyuk_fark = 0.0
    with torch.inference_mode():
        for ornek in ornekler:
            girdi = olcekle(ornek["image"]).unsqueeze(0)
            sonuc = model(girdi)
            pytorch = sonuc if domain else (sonuc,)
            onnx_sonuclari = oturum.run(output_names, {"image": girdi.numpy()})
            for onnx_sonucu, tensor in zip(onnx_sonuclari, pytorch, strict=True):
                beklenen = tensor.numpy()
                np.testing.assert_allclose(onnx_sonucu, beklenen, rtol=1e-4, atol=2e-5)
                en_buyuk_fark = max(en_buyuk_fark, float(np.max(np.abs(onnx_sonucu - beklenen))))

    ornek_bilgileri = []
    secilenler = ("AnnualCrop", "Forest", "Residential", "SeaLake")
    for ad in secilenler:
        etiket = list(SINIFLAR).index(ad)
        ornek = next(o for o in ornekler if o["label"] == o["prediction"] == etiket)
        dosya_adi = f"{ornek['tile']}.png"
        Image.fromarray(ornek["image"].permute(1, 2, 0).numpy()).save(varliklar / dosya_adi)
        ornek_bilgileri.append({"file": dosya_adi, "label": SINIFLAR[ad]})

    veri = {
        "imageSize": BOYUT,
        "classes": list(SINIFLAR.values()),
        "examples": ornek_bilgileri,
        "testAccuracy": rapor["test"]["accuracy"],
        "macroF1": rapor["test"]["macro_f1"],
        "testSize": rapor["split_sizes"]["test"],
        "temperature": upload.get("temperature", 1.0),
        "minScore": upload.get("min_score", 0.0),
        "domainCutoff": domain["min_logit"] if domain else None,
        "modelVersion": sha256(model_yolu.read_bytes()).hexdigest()[:12],
    }
    (web / "src" / "model-data.json").write_text(json.dumps(veri, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(KLASOR / "EUROSAT-DATA-LICENSE.txt", varliklar / "license.txt")
    print(f"{len(ornekler)} örnekte PyTorch ve ONNX çıktıları eşleşti. En büyük logit farkı {en_buyuk_fark:.6g}.")


if __name__ == "__main__":
    web_modelini_aktar()
