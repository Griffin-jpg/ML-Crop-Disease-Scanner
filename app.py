import gradio as gr
import torch
import numpy as np
import torchvision.transforms as T
from PIL import Image
from transformers import AutoModelForImageClassification

MODEL_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"

print("⏳ Loading model...")
model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
model.eval()
print("✅ Model ready!")

preprocess = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ── English Disease Database ───────────────────────────────────────────────────
DISEASE_DB = {
    "tomato late blight": {
        "cause": "Oomycete — Phytophthora infestans",
        "severity": "🔴 Very High",
        "symptoms": "Dark water-soaked lesions on leaves and stems, white mold on undersides.",
        "treatment": "Apply metalaxyl or cymoxanil fungicide immediately. Remove infected plants.",
        "prevention": "Plant certified seed, ensure good drainage, monitor humidity closely."
    },
    "tomato early blight": {
        "cause": "Fungus — Alternaria solani",
        "severity": "🟡 Moderate",
        "symptoms": "Dark brown spots with yellow halos forming concentric rings (bullseye pattern).",
        "treatment": "Apply chlorothalonil or mancozeb every 7–10 days during wet weather.",
        "prevention": "Crop rotation, remove infected material, avoid wetting foliage."
    },
    "tomato leaf mold": {
        "cause": "Fungus — Passalora fulva",
        "severity": "🟡 Moderate",
        "symptoms": "Yellow patches on upper leaf surface, olive-green mold on underside.",
        "treatment": "Improve ventilation. Apply copper-based fungicide.",
        "prevention": "Reduce humidity, avoid overhead irrigation, space plants well."
    },
    "tomato mosaic virus": {
        "cause": "Virus — Tomato Mosaic Virus (ToMV)",
        "severity": "🔴 High",
        "symptoms": "Mottled light/dark green mosaic pattern on leaves, stunted growth.",
        "treatment": "No cure. Remove and destroy infected plants immediately.",
        "prevention": "Use virus-resistant varieties, control aphids (vectors), sanitize tools."
    },
    "tomato yellow leaf curl virus": {
        "cause": "Virus — TYLCV (transmitted by whitefly)",
        "severity": "🔴 High",
        "symptoms": "Leaves curl upward and turn yellow, stunted plant growth.",
        "treatment": "No cure. Remove infected plants. Control whitefly population urgently.",
        "prevention": "Use reflective mulches, insect-proof nets, resistant varieties."
    },
    "tomato bacterial spot": {
        "cause": "Bacteria — Xanthomonas campestris",
        "severity": "🟡 Moderate",
        "symptoms": "Small, dark water-soaked spots on leaves, turning brown with yellow halo.",
        "treatment": "Apply copper-based bactericide. Avoid overhead watering.",
        "prevention": "Use disease-free seeds, crop rotation, avoid working in wet conditions."
    },
    "tomato septoria leaf spot": {
        "cause": "Fungus — Septoria lycopersici",
        "severity": "🟡 Moderate",
        "symptoms": "Small circular spots with dark borders and light centers on lower leaves.",
        "treatment": "Apply mancozeb or chlorothalonil. Remove heavily infected leaves.",
        "prevention": "Crop rotation, remove plant debris, avoid leaf wetness."
    },
    "tomato spider mites": {
        "cause": "Pest — Tetranychus urticae (Two-spotted spider mite)",
        "severity": "🟡 Moderate",
        "symptoms": "Tiny yellow or white stippling on leaves, fine webbing on undersides.",
        "treatment": "Apply miticide (abamectin or bifenazate). Increase humidity around plants.",
        "prevention": "Avoid water stress, introduce predatory mites, monitor regularly."
    },
    "tomato target spot": {
        "cause": "Fungus — Corynespora cassiicola",
        "severity": "🟡 Moderate",
        "symptoms": "Brown lesions with concentric rings on leaves, yellowing around spots.",
        "treatment": "Apply azoxystrobin or chlorothalonil fungicide.",
        "prevention": "Improve air circulation, avoid leaf wetness, remove infected debris."
    },
    "potato early blight": {
        "cause": "Fungus — Alternaria solani",
        "severity": "🟡 Moderate",
        "symptoms": "Dark brown spots with yellow halos forming concentric rings.",
        "treatment": "Apply chlorothalonil or mancozeb fungicide every 7–10 days.",
        "prevention": "Crop rotation, remove infected material, avoid wetting foliage."
    },
    "potato late blight": {
        "cause": "Oomycete — Phytophthora infestans",
        "severity": "🔴 Very High",
        "symptoms": "Water-soaked lesions turning brown-black, white mold on leaf undersides.",
        "treatment": "Apply metalaxyl or cymoxanil-based fungicide immediately.",
        "prevention": "Plant certified seed, ensure good drainage, monitor humidity."
    },
    "corn common rust": {
        "cause": "Fungus — Puccinia sorghi",
        "severity": "🟡 Moderate",
        "symptoms": "Small brick-red powdery pustules on both sides of leaves.",
        "treatment": "Apply azoxystrobin or propiconazole foliar fungicide.",
        "prevention": "Use resistant hybrids, scout fields early in the season."
    },
    "corn gray leaf spot": {
        "cause": "Fungus — Cercospora zeae-maydis",
        "severity": "🔴 High",
        "symptoms": "Long rectangular gray-tan lesions parallel to leaf veins.",
        "treatment": "Apply strobilurin or triazole fungicide.",
        "prevention": "Crop rotation, tillage to bury residue, plant tolerant varieties."
    },
    "corn northern leaf blight": {
        "cause": "Fungus — Setosphaeria turcica",
        "severity": "🔴 High",
        "symptoms": "Large cigar-shaped grayish-green to tan lesions up to 6 inches long.",
        "treatment": "Apply fungicides at first sign. Use resistant hybrids.",
        "prevention": "Crop rotation, remove infected debris, avoid overhead irrigation."
    },
    "apple scab": {
        "cause": "Fungus — Venturia inaequalis",
        "severity": "🟡 Moderate",
        "symptoms": "Olive-green to brown scab-like lesions on leaves and fruit.",
        "treatment": "Apply myclobutanil or captan fungicide. Remove fallen leaves.",
        "prevention": "Plant resistant varieties, prune for air circulation, rake fallen leaves."
    },
    "apple black rot": {
        "cause": "Fungus — Botryosphaeria obtusa",
        "severity": "🔴 High",
        "symptoms": "Brown to black circular lesions on leaves, frogeye leaf spot pattern.",
        "treatment": "Prune infected wood. Apply thiophanate-methyl or captan.",
        "prevention": "Remove mummified fruits and dead wood, improve air circulation."
    },
    "grape leaf blight": {
        "cause": "Fungus — Pseudocercospora vitis",
        "severity": "🟡 Moderate",
        "symptoms": "Irregular brown lesions with yellow borders on leaves.",
        "treatment": "Apply copper-based fungicide or mancozeb.",
        "prevention": "Prune for air flow, avoid overhead watering, remove infected leaves."
    },
    "grape black rot": {
        "cause": "Fungus — Guignardia bidwellii",
        "severity": "🔴 High",
        "symptoms": "Tan lesions with dark borders on leaves; fruit shrivels to black mummies.",
        "treatment": "Apply myclobutanil or mancozeb fungicide from bud break.",
        "prevention": "Remove mummified berries, prune for air circulation, spray preventively."
    },
}

# ── Urdu Disease Database ──────────────────────────────────────────────────────
DISEASE_DB_UR = {
    "tomato late blight": {
        "cause": "جراثیم — فائیٹوفتھورا انفیسٹانس",
        "severity": "🔴 بہت زیادہ خطرناک",
        "symptoms": "پتوں اور تنوں پر سیاہ پانی جذب شدہ دھبے، نیچے کی طرف سفید پھپھوندی۔",
        "treatment": "فوری طور پر میٹالیکسل یا سائموکسانل سپرے کریں۔ متاثرہ پودے ہٹا دیں۔",
        "prevention": "تصدیق شدہ بیج لگائیں، نکاسی آب کو یقینی بنائیں، نمی پر نظر رکھیں۔"
    },
    "tomato early blight": {
        "cause": "پھپھوندی — الٹرنیریا سولانی",
        "severity": "🟡 درمیانہ",
        "symptoms": "پیلے ہالے کے ساتھ گہرے بھورے دھبے، نشانہ نما حلقے بناتے ہیں۔",
        "treatment": "گیلے موسم میں ہر ۷ سے ۱۰ دن بعد کلوروتھالونل یا مانکوزیب لگائیں۔",
        "prevention": "فصل کی ادلہ بدلی، متاثرہ مواد ہٹانا، پتوں کو گیلا کرنے سے بچیں۔"
    },
    "tomato leaf mold": {
        "cause": "پھپھوندی — پاسالورا فلوا",
        "severity": "🟡 درمیانہ",
        "symptoms": "پتے کی اوپری سطح پر پیلے دھبے، نیچے زیتونی سبز پھپھوندی۔",
        "treatment": "ہوا کی روانی بہتر کریں۔ تانبے پر مبنی پھپھوندی کش لگائیں۔",
        "prevention": "نمی کم کریں، اوپر سے پانی دینے سے گریز کریں، پودوں کے درمیان فاصلہ رکھیں۔"
    },
    "tomato mosaic virus": {
        "cause": "وائرس — ٹماٹر موزیک وائرس",
        "severity": "🔴 زیادہ خطرناک",
        "symptoms": "پتوں پر ہلکے/گہرے سبز دھبے، پودے کی نشوونما رک جاتی ہے۔",
        "treatment": "کوئی علاج نہیں۔ متاثرہ پودوں کو فوری طور پر ہٹا دیں اور تلف کریں۔",
        "prevention": "مزاحم اقسام استعمال کریں، جوؤں کو کنٹرول کریں، اوزار صاف رکھیں۔"
    },
    "tomato yellow leaf curl virus": {
        "cause": "وائرس — TYLCV (سفید مکھی سے پھیلتا ہے)",
        "severity": "🔴 زیادہ خطرناک",
        "symptoms": "پتے اوپر کو مڑ جاتے اور پیلے ہو جاتے ہیں، پودے کی نشوونما رک جاتی ہے۔",
        "treatment": "کوئی علاج نہیں۔ متاثرہ پودے ہٹائیں۔ سفید مکھی فوری کنٹرول کریں۔",
        "prevention": "عکاسی ملچ، کیڑوں سے محفوظ جالی، مزاحم اقسام استعمال کریں۔"
    },
    "tomato bacterial spot": {
        "cause": "جراثیم — زینتھومونس کیمپسٹرس",
        "severity": "🟡 درمیانہ",
        "symptoms": "پتوں پر چھوٹے سیاہ پانی جذب شدہ دھبے، پیلے ہالے کے ساتھ بھورے ہو جاتے ہیں۔",
        "treatment": "تانبے پر مبنی جراثیم کش لگائیں۔ اوپر سے پانی دینے سے گریز کریں۔",
        "prevention": "بیماری سے پاک بیج، فصل کی ادلہ بدلی، گیلے حالات میں کام نہ کریں۔"
    },
    "tomato septoria leaf spot": {
        "cause": "پھپھوندی — سیپٹوریا لائکوپرسیسی",
        "severity": "🟡 درمیانہ",
        "symptoms": "نچلے پتوں پر ہلکے مرکز اور گہرے کناروں والے چھوٹے گول دھبے۔",
        "treatment": "مانکوزیب یا کلوروتھالونل لگائیں۔ بہت زیادہ متاثرہ پتے ہٹائیں۔",
        "prevention": "فصل کی ادلہ بدلی، پودوں کا کچرا ہٹائیں، پتوں کو گیلا کرنے سے بچیں۔"
    },
    "tomato spider mites": {
        "cause": "کیڑا — ٹیٹرانائیکس یورٹیکی (دو دھبے والا مکڑی گھن)",
        "severity": "🟡 درمیانہ",
        "symptoms": "پتوں پر چھوٹے پیلے یا سفید دھبے، نیچے باریک جالا۔",
        "treatment": "مائٹی سائیڈ (ابامیکٹن یا بائفینازیٹ) لگائیں۔ پودوں کے آس پاس نمی بڑھائیں۔",
        "prevention": "پانی کی کمی سے بچیں، شکاری گھن متعارف کرائیں، باقاعدہ نگرانی کریں۔"
    },
    "tomato target spot": {
        "cause": "پھپھوندی — کوری نیسپورا کاسیکولا",
        "severity": "🟡 درمیانہ",
        "symptoms": "پتوں پر حلقوں والے بھورے دھبے، اردگرد پیلاہٹ۔",
        "treatment": "ازوکسی اسٹروبن یا کلوروتھالونل پھپھوندی کش لگائیں۔",
        "prevention": "ہوا کی روانی بہتر کریں، پتوں کو گیلا ہونے سے بچائیں، متاثرہ کچرا ہٹائیں۔"
    },
    "potato early blight": {
        "cause": "پھپھوندی — الٹرنیریا سولانی",
        "severity": "🟡 درمیانہ",
        "symptoms": "پیلے ہالے کے ساتھ گہرے بھورے دھبے، حلقے بناتے ہیں۔",
        "treatment": "ہر ۷ سے ۱۰ دن بعد کلوروتھالونل یا مانکوزیب پھپھوندی کش لگائیں۔",
        "prevention": "فصل کی ادلہ بدلی، متاثرہ مواد ہٹائیں، پتوں کو گیلا کرنے سے بچیں۔"
    },
    "potato late blight": {
        "cause": "جراثیم — فائیٹوفتھورا انفیسٹانس",
        "severity": "🔴 بہت زیادہ خطرناک",
        "symptoms": "پانی جذب شدہ دھبے جو بھورے کالے ہو جاتے ہیں، نیچے سفید پھپھوندی۔",
        "treatment": "فوری طور پر میٹالیکسل یا سائموکسانل پر مبنی پھپھوندی کش لگائیں۔",
        "prevention": "تصدیق شدہ بیج لگائیں، نکاسی آب یقینی بنائیں، نمی پر نظر رکھیں۔"
    },
    "corn common rust": {
        "cause": "پھپھوندی — پکسینیا سورگھی",
        "severity": "🟡 درمیانہ",
        "symptoms": "پتوں کے دونوں طرف چھوٹی اینٹ کی رنگ والی پاؤڈر نما گانٹھیں۔",
        "treatment": "ازوکسی اسٹروبن یا پروپیکونازول فولیئر پھپھوندی کش لگائیں۔",
        "prevention": "مزاحم ہائبرڈ استعمال کریں، موسم کے شروع میں کھیتوں کا معائنہ کریں۔"
    },
    "corn gray leaf spot": {
        "cause": "پھپھوندی — سرکوسپورا زیے-مائیڈس",
        "severity": "🔴 زیادہ خطرناک",
        "symptoms": "پتوں کی رگوں کے متوازی لمبے مستطیل سرمئی بھورے دھبے۔",
        "treatment": "اسٹروبیلیورن یا ٹرائیازول پھپھوندی کش لگائیں۔",
        "prevention": "فصل کی ادلہ بدلی، کچرے کو زمین میں دبانا، برداشت کرنے والی اقسام لگائیں۔"
    },
    "corn northern leaf blight": {
        "cause": "پھپھوندی — سیٹوسفیریا ٹرسیکا",
        "severity": "🔴 زیادہ خطرناک",
        "symptoms": "۶ انچ تک لمبے سگار کی شکل کے سرمئی سبز سے تن رنگ دھبے۔",
        "treatment": "پہلی علامت پر پھپھوندی کش لگائیں۔ مزاحم ہائبرڈ استعمال کریں۔",
        "prevention": "فصل کی ادلہ بدلی، متاثرہ کچرا ہٹائیں، اوپر سے پانی دینے سے گریز کریں۔"
    },
    "apple scab": {
        "cause": "پھپھوندی — وینٹوریا اینیکوالس",
        "severity": "🟡 درمیانہ",
        "symptoms": "پتوں اور پھلوں پر زیتونی سبز سے بھورے خارش نما دھبے۔",
        "treatment": "مائکلوبیوٹانل یا کیپٹن پھپھوندی کش لگائیں۔ گرے ہوئے پتے ہٹائیں۔",
        "prevention": "مزاحم اقسام لگائیں، ہوا کی روانی کے لیے چھانٹیں، گرے پتے اکٹھے کریں۔"
    },
    "apple black rot": {
        "cause": "پھپھوندی — بوٹریوسفیریا اوبٹیوسا",
        "severity": "🔴 زیادہ خطرناک",
        "symptoms": "پتوں پر بھورے سے کالے گول دھبے، مینڈک کی آنکھ جیسا نمونہ۔",
        "treatment": "متاثرہ لکڑی کاٹیں۔ تھیوفینیٹ میتھائل یا کیپٹن لگائیں۔",
        "prevention": "خشک پھل اور مری ہوئی لکڑی ہٹائیں، ہوا کی روانی بہتر کریں۔"
    },
    "grape leaf blight": {
        "cause": "پھپھوندی — سیوڈوسرکوسپورا وٹس",
        "severity": "🟡 درمیانہ",
        "symptoms": "پتوں پر پیلے کناروں والے بے ترتیب بھورے دھبے۔",
        "treatment": "تانبے پر مبنی پھپھوندی کش یا مانکوزیب لگائیں۔",
        "prevention": "چھانٹ کر ہوا کا بہاؤ بہتر کریں، اوپر سے پانی نہ دیں، متاثرہ پتے ہٹائیں۔"
    },
    "grape black rot": {
        "cause": "پھپھوندی — گوائنارڈیا بیڈویلی",
        "severity": "🔴 زیادہ خطرناک",
        "symptoms": "پتوں پر گہرے کناروں والے تن رنگ دھبے؛ پھل سکڑ کر کالی ممی بن جاتا ہے۔",
        "treatment": "کلی نکلنے سے مائکلوبیوٹانل یا مانکوزیب پھپھوندی کش لگائیں۔",
        "prevention": "خشک بیریاں ہٹائیں، ہوا کی روانی کے لیے چھانٹیں، احتیاطی سپرے کریں۔"
    },
}

HEALTHY_UR = {
    "cause": "کوئی بیماری نہیں — N/A",
    "severity": "🟢 بالکل ٹھیک",
    "symptoms": "پتہ صحت مند نظر آتا ہے، بیماری کی کوئی علامت نہیں۔",
    "treatment": "کوئی علاج ضروری نہیں۔ موجودہ دیکھ بھال جاری رکھیں۔",
    "prevention": "باقاعدہ نگرانی، مناسب پانی، اور متوازن کھاد جاری رکھیں۔"
}

GENERIC_UR = {
    "cause": "پھپھوندی / جراثیم / وائرس",
    "severity": "🟡 درمیانہ تا زیادہ",
    "symptoms": "پتے کی سطح پر غیر معمولی رنگ یا دھبے پائے گئے۔",
    "treatment": "مناسب پھپھوندی کش یا جراثیم کش لگائیں۔ مقامی زرعی ماہر سے رابطہ کریں۔",
    "prevention": "فصل کی ادلہ بدلی، متاثرہ کچرا ہٹائیں، مزاحم اقسام استعمال کریں۔"
}


def get_disease_info(label: str, urdu: bool = False):
    db = DISEASE_DB_UR if urdu else DISEASE_DB
    label_clean = label.lower().strip()
    for key, info in db.items():
        if key in label_clean:
            return info
    if "healthy" in label_clean:
        if urdu:
            return HEALTHY_UR
        return {
            "cause": "N/A — No pathogen detected",
            "severity": "🟢 None",
            "symptoms": "Plant/leaf appears healthy with no visible disease symptoms.",
            "treatment": "No treatment required. Maintain current care routine.",
            "prevention": "Continue regular monitoring, proper watering, and balanced fertilization."
        }
    if urdu:
        return GENERIC_UR
    return {
        "cause": "Fungal / Bacterial / Viral pathogen",
        "severity": "🟡 Moderate–High",
        "symptoms": "Discoloration or abnormal spots detected on leaf surface.",
        "treatment": "Apply appropriate fungicide or bactericide. Consult local agronomist.",
        "prevention": "Practice crop rotation, remove infected debris, use resistant varieties."
    }


def is_likely_plant(image: Image.Image) -> bool:
    arr = np.array(image.convert("RGB").resize((128, 128)), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    green_px = (g > r + 15) & (g > b + 15) & (g > 60)
    return (green_px.sum() / green_px.size) > 0.08


def build_result_html(raw_label, best_conf, info, is_healthy, urdu=False):
    best_name = raw_label.replace("___", " — ").replace("_", " ").title()
    status_color = "#4ade80" if is_healthy else "#f87171"
    if urdu:
        status_text = "✅ صحت مند" if is_healthy else "⚠️ بیماری کا پتہ چلا"
        dir_attr = 'dir="rtl" style="text-align:right;font-family:\'Noto Nastaliq Urdu\',\'Jameel Noori Nastaleeq\',serif;"'
    else:
        status_text = "✅ HEALTHY" if is_healthy else "⚠️ DISEASE DETECTED"
        dir_attr = ''

    urdu_note = ''
    if urdu:
        urdu_note = '<div style="margin-top:14px;padding:10px 14px;background:rgba(244,162,97,0.08);border:1px solid rgba(244,162,97,0.3);border-radius:8px;font-size:0.78rem;color:#f4a261;text-align:right;direction:rtl;font-family:Noto Nastaliq Urdu,serif;">⚠️ <strong>اہم نوٹ:</strong> یہ AI صرف تشخیص میں مدد کرتا ہے۔ علاج سے پہلے کسی تجربہ کار زرعی ماہر سے ضرور رابطہ کریں۔</div>'

    return f"""
    <div class="result-card">
      <div class="result-status" style="color:{status_color}">{status_text}</div>
      <div class="result-disease">{best_name}</div>
      <div class="conf-bar-wrap">
        <div class="conf-bar-fill" style="width:{best_conf*100:.0f}%;background:{status_color}33;border-right:3px solid {status_color};"></div>
        <span class="conf-label">{best_conf*100:.1f}% confidence</span>
      </div>
      <div class="info-grid" {dir_attr}>
        <div class="info-item">
          <span class="info-label">🦠 {'وجہ' if urdu else 'Cause'}</span>
          <span class="info-value">{info['cause']}</span>
        </div>
        <div class="info-item">
          <span class="info-label">📊 {'شدت' if urdu else 'Severity'}</span>
          <span class="info-value">{info['severity']}</span>
        </div>
        <div class="info-item full-width">
          <span class="info-label">🔍 {'علامات' if urdu else 'Symptoms'}</span>
          <span class="info-value">{info['symptoms']}</span>
        </div>
        <div class="info-item full-width">
          <span class="info-label">💊 {'علاج' if urdu else 'Treatment'}</span>
          <span class="info-value">{info['treatment']}</span>
        </div>
        <div class="info-item full-width">
          <span class="info-label">🛡️ {'احتیاط' if urdu else 'Prevention'}</span>
          <span class="info-value">{info['prevention']}</span>
        </div>
      </div>
      {urdu_note}
    </div>
    """


# Store last inference result for language toggle
_last = {}


def detect_disease(image):
    global _last
    _last = {}

    if image is None:
        return "", gr.update(value="", visible=False), gr.update(visible=False), gr.update(visible=False)

    if not is_likely_plant(image):
        err = (
            '<div class="result-invalid">'
            '<div class="invalid-icon">🚫</div>'
            '<h3>Not a Plant / Leaf</h3>'
            '<p>This image doesn\'t appear to be a plant or leaf.<br>'
            'Please upload a <strong>clear photo of a crop plant or leaf</strong>.</p>'
            '<p style="margin-top:12px;font-size:0.8rem;color:#fca5a5;direction:rtl;font-family:Noto Nastaliq Urdu,serif;">'
            'مہربانی کرکے پودے یا پتے کی واضح تصویر اپلوڈ کریں۔</p>'
            '</div>'
        )
        return err, gr.update(value="", visible=False), gr.update(visible=False), gr.update(visible=False)

    tensor = preprocess(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = model(tensor).logits

    probs    = torch.softmax(logits, dim=-1)[0]
    top5     = probs.topk(5)
    top5_idx = top5.indices.tolist()
    top5_val = top5.values.tolist()

    raw_label  = model.config.id2label[top5_idx[0]]
    best_conf  = top5_val[0]
    is_healthy = "healthy" in raw_label.lower()
    info       = get_disease_info(raw_label, urdu=False)

    _last["raw_label"]  = raw_label
    _last["best_conf"]  = best_conf
    _last["is_healthy"] = is_healthy

    result_html = build_result_html(raw_label, best_conf, info, is_healthy, urdu=False)

    lines = []
    for i, (idx, score) in enumerate(zip(top5_idx[1:], top5_val[1:]), 2):
        lbl  = model.config.id2label[idx].replace("___", " — ").replace("_", " ").title()
        fill = int(score * 28)
        bar  = "█" * fill + "░" * (28 - fill)
        lines.append(f"#{i}  {lbl}\n    [{bar}]  {score*100:.1f}%")
    other_text = "\n\n".join(lines)

    return (
        result_html,
        gr.update(value=other_text, visible=True),
        gr.update(visible=True),
        gr.update(visible=True),
    )


def translate_to_urdu():
    if not _last:
        return '<div style="color:#8aad99;padding:20px 0;direction:rtl;font-family:Noto Nastaliq Urdu,serif;">پہلے ایک پودے یا پتے کی تصویر اپلوڈ کریں۔</div>'
    info = get_disease_info(_last["raw_label"], urdu=True)
    return build_result_html(_last["raw_label"], _last["best_conf"], info, _last["is_healthy"], urdu=True)


def translate_to_english():
    if not _last:
        return '<div style="color:#8aad99;padding:20px 0;">Upload a plant/leaf photo and click Analyze to begin.</div>'
    info = get_disease_info(_last["raw_label"], urdu=False)
    return build_result_html(_last["raw_label"], _last["best_conf"], info, _last["is_healthy"], urdu=False)


# ── CSS ────────────────────────────────────────────────────────────────────────
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Lato:wght@300;400;700&family=Noto+Nastaliq+Urdu&display=swap');
:root {
    --bg:#0d1f16; --surface:#152b1e; --surface2:#1c3826; --border:#2a5040;
    --green:#3ddc84; --amber:#f4a261; --text:#e8f5ee; --text-dim:#8aad99;
    --radius:16px;
}
*, *::before, *::after { box-sizing:border-box; }
body, .gradio-container { background:var(--bg) !important; font-family:'Lato',sans-serif !important; }
.gradio-container * { color:var(--text) !important; }
.gradio-container .block, .gradio-container > div { background:transparent !important; }

.app-header { background:linear-gradient(135deg,#0a1a10,var(--surface2));
  border:1px solid var(--border); border-radius:var(--radius);
  padding:40px 36px 32px; margin-bottom:24px; position:relative; overflow:hidden; }
.app-header::before { content:''; position:absolute; top:-60px; right:-60px;
  width:220px; height:220px;
  background:radial-gradient(circle,rgba(61,220,132,0.12) 0%,transparent 70%); }
.app-header h1 { font-family:'Syne',sans-serif !important; font-size:2.6rem !important;
  font-weight:800 !important; margin:0 0 6px !important; letter-spacing:-1px; line-height:1; }
.app-header h1 span { color:var(--green); }
.app-header p { color:var(--text-dim) !important; font-size:0.95rem; margin:0 0 20px !important; }
.badges { display:flex; gap:8px; flex-wrap:wrap; margin-bottom:16px; }
.badge { background:rgba(61,220,132,0.08); border:1px solid rgba(61,220,132,0.25);
  border-radius:100px; padding:4px 14px; font-size:0.72rem; font-weight:700;
  color:var(--green) !important; letter-spacing:0.5px; text-transform:uppercase; }

.info-row { display:flex; gap:12px; flex-wrap:wrap; margin-top:4px; }
.info-box { background:rgba(255,255,255,0.05); border:1px solid var(--border);
  border-radius:10px; padding:12px 16px; flex:1; min-width:200px; }
.info-box .ib-title { font-family:'Syne',sans-serif; font-size:0.68rem; font-weight:700;
  letter-spacing:1px; text-transform:uppercase; color:var(--green); margin-bottom:8px; }
.info-box .ib-list { font-size:0.78rem; color:var(--text-dim); line-height:1.9; }

.left-panel, .right-panel { background:var(--surface) !important;
  border:1px solid var(--border) !important; border-radius:var(--radius) !important;
  padding:24px !important; }
.section-title { font-family:'Syne',sans-serif !important; font-size:0.78rem !important;
  font-weight:700 !important; letter-spacing:1.5px !important; text-transform:uppercase !important;
  color:var(--green) !important; margin:0 0 14px !important; }
.upload-hints { font-size:0.8rem; color:var(--text-dim) !important; margin-top:10px; line-height:1.8; }

#analyze-btn { background:var(--green) !important; color:#0a1a10 !important;
  border:none !important; border-radius:100px !important;
  font-family:'Syne',sans-serif !important; font-size:0.95rem !important;
  font-weight:700 !important; padding:14px 0 !important; width:100% !important;
  margin-top:16px !important; cursor:pointer !important;
  box-shadow:0 4px 20px rgba(61,220,132,0.3) !important; transition:all 0.2s !important; }
#analyze-btn:hover { background:#5aeaa0 !important; transform:translateY(-2px) !important; }

.lang-row { display:flex; gap:10px; margin-bottom:14px; }
#btn-en { background:rgba(61,220,132,0.15) !important; color:var(--green) !important;
  border:1px solid rgba(61,220,132,0.4) !important; border-radius:100px !important;
  font-size:0.8rem !important; font-weight:700 !important; padding:7px 18px !important;
  cursor:pointer !important; transition:all 0.2s !important; flex:1; }
#btn-ur { background:rgba(244,162,97,0.12) !important; color:var(--amber) !important;
  border:1px solid rgba(244,162,97,0.35) !important; border-radius:100px !important;
  font-size:0.8rem !important; font-weight:700 !important; padding:7px 18px !important;
  cursor:pointer !important; transition:all 0.2s !important; flex:1; }
#btn-en:hover { background:rgba(61,220,132,0.3) !important; }
#btn-ur:hover { background:rgba(244,162,97,0.25) !important; }

.result-card { background:var(--surface2); border:1px solid var(--border);
  border-radius:14px; padding:24px; }
.result-status { font-family:'Syne',sans-serif; font-size:0.75rem; font-weight:700;
  letter-spacing:2px; text-transform:uppercase; margin-bottom:6px; }
.result-disease { font-family:'Syne',sans-serif; font-size:1.5rem; font-weight:700;
  margin-bottom:14px; line-height:1.2; }
.conf-bar-wrap { position:relative; background:rgba(255,255,255,0.05); border-radius:6px;
  height:32px; margin-bottom:20px; overflow:hidden; display:flex; align-items:center; }
.conf-bar-fill { position:absolute; left:0; top:0; bottom:0; border-radius:6px; }
.conf-label { position:relative; padding-left:12px; font-size:0.82rem; font-weight:700; z-index:1; }
.info-grid { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
.info-item { display:flex; flex-direction:column; gap:4px; }
.info-item.full-width { grid-column:1 / -1; }
.info-label { font-size:0.7rem; font-weight:700; letter-spacing:1px;
  text-transform:uppercase; color:var(--text-dim); }
.info-value { font-size:0.88rem; line-height:1.6; }
.result-invalid { background:rgba(248,113,113,0.08); border:1px solid rgba(248,113,113,0.3);
  border-radius:14px; padding:32px 24px; text-align:center; }
.invalid-icon { font-size:2.5rem; margin-bottom:10px; }
.result-invalid h3 { font-family:'Syne',sans-serif; font-size:1.2rem;
  color:#f87171 !important; margin:0 0 8px; }
.result-invalid p { color:var(--text-dim) !important; font-size:0.9rem; }

#other-preds textarea { background:var(--surface2) !important;
  border:1px solid var(--border) !important; border-radius:12px !important;
  color:var(--text-dim) !important; font-family:'Courier New',monospace !important;
  font-size:0.76rem !important; padding:14px !important; line-height:1.7 !important; }
#other-preds label span { font-family:'Syne',sans-serif !important; font-size:0.72rem !important;
  font-weight:700 !important; letter-spacing:1px !important; text-transform:uppercase !important;
  color:var(--text-dim) !important; }

.app-footer { text-align:center; padding:20px 0 8px; font-size:0.75rem;
  color:var(--text-dim) !important; border-top:1px solid var(--border); margin-top:24px; }
"""

# ── UI ─────────────────────────────────────────────────────────────────────────
with gr.Blocks(title="CropScan AI") as app:  # ✅ css moved to launch()

    gr.HTML("""
    <div class="app-header">
      <h1>Crop<span>Scan</span> AI</h1>
      <p>Instant plant &amp; leaf disease diagnosis powered by deep learning — built for Pakistani farmers</p>
      <div class="badges">
        <span class="badge">🧠 MobileNetV2</span>
        <span class="badge">🌿 38 Disease Classes</span>
        <span class="badge">📸 PlantVillage Dataset</span>
        <span class="badge">🇵🇰 Urdu Support</span>
      </div>
      <div class="info-row">
        <div class="info-box">
          <div class="ib-title">🦠 Detectable Diseases (38 Total)</div>
          <div class="ib-list">
            <strong>Tomato (10):</strong> Late Blight · Early Blight · Leaf Mold · Mosaic Virus · Yellow Leaf Curl · Bacterial Spot · Septoria Spot · Spider Mites · Target Spot · Healthy<br>
            <strong>Potato (3):</strong> Early Blight · Late Blight · Healthy<br>
            <strong>Corn (4):</strong> Common Rust · Gray Leaf Spot · Northern Blight · Healthy<br>
            <strong>Apple (4):</strong> Scab · Black Rot · Cedar Rust · Healthy<br>
            <strong>Grape (4):</strong> Black Rot · Esca · Leaf Blight · Healthy<br>
            <strong>Others (13):</strong> Orange · Peach · Cherry · Strawberry · Soybean · Pepper · Squash · Raspberry · Blueberry
          </div>
        </div>
        <div class="info-box">
          <div class="ib-title">🌾 Recommended Crops</div>
          <div class="ib-list">
            ✅ <strong>Best accuracy:</strong><br>
            Tomato · Potato · Corn · Apple · Grape<br><br>
            🟡 <strong>Also supported:</strong><br>
            Pepper · Squash · Strawberry · Peach<br>
            Cherry · Orange · Soybean · Raspberry · Blueberry<br><br>
            
          </div>
        </div>
      </div>
    </div>
    """)

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, elem_classes="left-panel"):
            gr.HTML('<p class="section-title">📸 Upload Plant / Leaf Image</p>')
            image_input = gr.Image(
                type="pil",
                label="",
                height=300,
            )  # ✅ removed unsupported show_fullscreen_button / show_download_button
            gr.HTML("""
            <div class="upload-hints">
              📌 <strong>Tips for best results:</strong><br>
              • You can upload a full plant or a close-up of a leaf<br>
              • Make sure the plant/leaf is clearly visible<br>
              • Good natural lighting gives the most accurate result<br>
              • Avoid blurry or very dark photos
            </div>
            """)
            analyze_btn = gr.Button("🔬  Analyze Plant / Leaf", elem_id="analyze-btn")

        with gr.Column(scale=1, elem_classes="right-panel"):
            gr.HTML('<p class="section-title">🧬 Diagnosis Result</p>')

            with gr.Row(elem_classes="lang-row"):
                btn_en = gr.Button("🇬🇧 English", elem_id="btn-en")
                btn_ur = gr.Button("🇵🇰 اردو میں دیکھیں", elem_id="btn-ur")

            result_html = gr.HTML(
                value='<div style="color:#8aad99;font-size:0.9rem;padding:20px 0;">'
                      'Upload a plant/leaf photo and click '
                      '<strong style="color:#3ddc84">Analyze Plant / Leaf</strong> to begin.</div>'
            )
            other_preds = gr.Textbox(
                label="OTHER PREDICTIONS  (click to expand)",
                lines=7, interactive=False,
                elem_id="other-preds", visible=False,
            )
            disclaimer = gr.HTML(
                value='<div style="background:rgba(244,162,97,0.08);border:1px solid '
                      'rgba(244,162,97,0.3);border-radius:10px;padding:12px 16px;'
                      'font-size:0.78rem;color:#f4a261;margin-top:12px;line-height:1.5;">'
                      '⚠️ <strong>Disclaimer:</strong> CropScan AI is a diagnostic aid only. '
                      'Always verify results with a certified agricultural expert before applying any treatments.</div>',
                visible=False,
            )

    analyze_btn.click(
        fn=detect_disease,
        inputs=[image_input],
        outputs=[result_html, other_preds, disclaimer, other_preds],
    )

    btn_ur.click(fn=translate_to_urdu, inputs=[], outputs=[result_html])
    btn_en.click(fn=translate_to_english, inputs=[], outputs=[result_html])

    gr.HTML('<div class="app-footer">CropScan AI &nbsp;·&nbsp; MobileNetV2 + Gradio &nbsp;·&nbsp; 🇵🇰 Pakistan</div>')

app.launch(css=CSS)  # ✅ css passed here for Gradio 6 compatibility