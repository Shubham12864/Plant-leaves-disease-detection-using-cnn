"""Canonical plant pathology taxonomy, preprocessing, and pathogen-accurate treatment advisories.

Single source of truth shared across training, evaluation, CLI, Gradio, and model export
to prevent class-list or mapping drift across modules.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from PIL import Image
import torchvision.transforms.functional as TF

CLASSES_38: List[str] = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(CLASSES_38)}
CROPS_14: List[str] = sorted({c.split("___")[0] for c in CLASSES_38})
CROP_TO_IDX: Dict[str, int] = {cr: i for i, cr in enumerate(CROPS_14)}
CLASS_TO_CROP_IDX: Dict[int, int] = {
    i: CROP_TO_IDX[c.split("___")[0]] for i, c in enumerate(CLASSES_38)
}

CROP_TO_BOTANICAL_FAMILY: Dict[str, str] = {
    "Apple": "Rosaceae",
    "Blueberry": "Ericaceae",
    "Cherry_(including_sour)": "Rosaceae",
    "Corn_(maize)": "Poaceae",
    "Grape": "Vitaceae",
    "Orange": "Rutaceae",
    "Peach": "Rosaceae",
    "Pepper,_bell": "Solanaceae",
    "Potato": "Solanaceae",
    "Raspberry": "Rosaceae",
    "Soybean": "Fabaceae",
    "Squash": "Cucurbitaceae",
    "Strawberry": "Rosaceae",
    "Tomato": "Solanaceae",
}

BOTANICAL_FAMILIES_8: List[str] = sorted(set(CROP_TO_BOTANICAL_FAMILY.values()))

_CROP_DISPLAY_NAMES: Dict[str, str] = {
    "Apple": "Apple",
    "Blueberry": "Blueberry",
    "Cherry_(including_sour)": "Cherry (Including Sour)",
    "Corn_(maize)": "Corn (Maize)",
    "Grape": "Grape",
    "Orange": "Orange",
    "Peach": "Peach",
    "Pepper,_bell": "Bell Pepper",
    "Potato": "Potato",
    "Raspberry": "Raspberry",
    "Soybean": "Soybean",
    "Squash": "Squash",
    "Strawberry": "Strawberry",
    "Tomato": "Tomato",
}

_CONDITION_DISPLAY_OVERRIDES: Dict[str, str] = {
    "Apple_scab": "Apple Scab",
    "Black_rot": "Black Rot",
    "Cedar_apple_rust": "Cedar Apple Rust",
    "Powdery_mildew": "Powdery Mildew",
    "Cercospora_leaf_spot Gray_leaf_spot": "Cercospora Leaf Spot (Gray Leaf Spot)",
    "Common_rust_": "Common Rust",
    "Northern_Leaf_Blight": "Northern Leaf Blight",
    "Esca_(Black_Measles)": "Esca (Black Measles)",
    "Leaf_blight_(Isariopsis_Leaf_Spot)": "Leaf Blight (Isariopsis Leaf Spot)",
    "Haunglongbing_(Citrus_greening)": "Huanglongbing (Citrus Greening)",
    "Bacterial_spot": "Bacterial Spot",
    "Early_blight": "Early Blight",
    "Late_blight": "Late Blight",
    "Leaf_scorch": "Leaf Scorch",
    "Leaf_Mold": "Leaf Mold",
    "Septoria_leaf_spot": "Septoria Leaf Spot",
    "Spider_mites Two-spotted_spider_mite": "Spider Mites (Two-Spotted Spider Mite)",
    "Target_Spot": "Target Spot",
    "Tomato_Yellow_Leaf_Curl_Virus": "Tomato Yellow Leaf Curl Virus",
    "Tomato_mosaic_virus": "Tomato Mosaic Virus",
    "healthy": "Healthy",
}

# Exact 28-class mapping matching data/manifests/plantdoc_to_plantvillage_map.csv.
PLANTDOC_TO_PV_MAP: Dict[str, str] = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def preprocess_pil_image(img_pil: Image.Image, target_size: int = 224, center_crop: bool = True) -> Image.Image:
    """Resize and optionally center-crop a PIL image while preserving aspect ratio.

    Prevents geometric distortion when non-square field smartphone photos are passed
    to a 224x224 CNN input.
    """
    img_rgb = img_pil.convert("RGB")
    if not center_crop:
        return img_rgb.resize((target_size, target_size), Image.Resampling.BILINEAR)
    w, h = img_rgb.size
    if w == target_size and h == target_size:
        return img_rgb
    # Scale shortest edge to int(target_size * 256 / 224) then center-crop
    short_target = int(round(target_size * 256 / 224))
    scale = short_target / min(w, h)
    new_w, new_h = max(target_size, int(round(w * scale))), max(target_size, int(round(h * scale)))
    resized = img_rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    return TF.center_crop(resized, [target_size, target_size])


def format_disease_display_name(disease_code: str, include_crop: bool = False) -> str:
    """Format a canonical PlantVillage label for UI display, fixing known dataset typos."""
    if "___" in disease_code:
        raw_crop, raw_cond = disease_code.split("___", 1)
    else:
        raw_crop, raw_cond = "", disease_code

    cond_clean = _CONDITION_DISPLAY_OVERRIDES.get(raw_cond)
    if cond_clean is None:
        cond_clean = (
            raw_cond.replace("Haunglongbing", "Huanglongbing")
            .strip("_")
            .replace("_", " ")
        )

    if not include_crop or not raw_crop:
        return cond_clean
    crop_clean = _CROP_DISPLAY_NAMES.get(raw_crop, raw_crop.replace("_", " "))
    return f"{crop_clean} — {cond_clean}"


_STANDARD_REGULATORY_NOTE = (
    "Verify current local product registration, crop-specific pre-harvest interval (PHI), "
    "re-entry interval (REI), and PPE requirements before application; avoid restricted or "
    "banned actives (e.g., chlorothalonil, mancozeb, imidacloprid, or agricultural antibiotics where prohibited)."
)


def _profile(
    code: str,
    *,
    pathogen: str,
    kingdom_group: str,
    frac_irac_code: str,
    target_site: str,
    organic: str,
    chemical: str,
    cultural: str,
    regulatory_note: str = _STANDARD_REGULATORY_NOTE,
) -> Dict[str, str]:
    """Construct a complete structured pathology and treatment profile for one canonical class."""
    crop = code.split("___")[0]
    return {
        "display_name": format_disease_display_name(code),
        "crop": crop,
        "botanical_family": CROP_TO_BOTANICAL_FAMILY[crop],
        "pathogen": pathogen,
        "kingdom_group": kingdom_group,
        "frac_irac_code": frac_irac_code,
        "target_site": target_site,
        "organic": organic,
        "chemical": chemical,
        "cultural": cultural,
        "regulatory_note": regulatory_note,
    }


def _healthy_profile(code: str, cultural_note: str) -> Dict[str, str]:
    """Build a standardized healthy-control profile with crop-appropriate cultural advice."""
    crop_label = _CROP_DISPLAY_NAMES[code.split("___")[0]]
    return _profile(
        code,
        pathogen="None (Healthy host foliage)",
        kingdom_group="Healthy",
        frac_irac_code="None (No active intervention required)",
        target_site="None",
        organic=f"{crop_label} foliage appears healthy. Maintain living soil organic matter, compost, and beneficial rhizosphere microbes without unnecessary bio-pesticides.",
        chemical="No fungicide, bactericide, or miticide required. Maintain soil-test-guided balanced macro- and micronutrient fertility.",
        cultural=cultural_note,
        regulatory_note=(
            "No pesticide application warranted on healthy foliage. For any future preventive input, "
            "verify local registration, PHI, REI, and PPE, and avoid banned actives (e.g., chlorothalonil, "
            "mancozeb, imidacloprid, or agricultural antibiotics where prohibited)."
        ),
    )


def _late_blight_profile(code: str, cultural: str) -> Dict[str, str]:
    """Shared oomycete profile for Phytophthora infestans on Solanaceae hosts."""
    return _profile(
        code,
        pathogen="Phytophthora infestans",
        kingdom_group="Oomycete (Stramenopila)",
        frac_irac_code="FRAC 40 (CAA) / FRAC 21 (QiI) / FRAC M01 (Inorganic)",
        target_site=(
            "Oomycete cellulose/beta-glucan cell wall synthesis via Cellulose synthase 3 "
            "(PiCesA3, UniProt A5A5Z5; Gly1105 locus) and mitochondrial Complex III Qi site "
            "(Cytochrome b, UniProt Q9T253)"
        ),
        organic=(
            "Apply fixed copper hydroxide (PubChem CID 164826, FRAC M01) preventively ahead of cool, "
            "wet weather; immediately remove and bag infected foliage to curb sporangial spread."
        ),
        chemical=(
            "Oomycetes have cellulose/beta-glucan cell walls and lack ergosterol, so true-fungal DMIs "
            "(FRAC 3) are ineffective. Rotate FRAC 40 CAA mandipropamid (PubChem CID 11292824, targeting PiCesA3) "
            "with FRAC 21 QiI cyazofamid (PubChem CID 9862076, targeting cytochrome b Qi site) alongside a "
            "registered multi-site protectant."
        ),
        cultural=cultural,
        regulatory_note=(
            "Verify local registration, seasonal copper accumulation caps, PHI, REI, and PPE; "
            "strictly observe FRAC 40/21 consecutive-spray limits and avoid chlorothalonil or mancozeb where banned."
        ),
    )


def _early_blight_profile(code: str, cultural: str) -> Dict[str, str]:
    """Shared Alternaria solani (Ascomycota) profile for Potato and Tomato Early Blight."""
    return _profile(
        code,
        pathogen="Alternaria solani",
        kingdom_group="True Fungus (Ascomycota)",
        frac_irac_code="FRAC 11 (QoI) / FRAC 3 (DMI) / FRAC 7 (SDHI) / FRAC M01",
        target_site=(
            "Fungal chitin/ergosterol pathways: Sterol 14-alpha-demethylase (CYP51, cf. UniProt A0A6B9DHB4), "
            "mitochondrial Complex III Qo site (Cytochrome b cytb, UniProt Q1ADD4), and Complex II "
            "succinate dehydrogenase (SdhB/SdhD, UniProt S5TR70 / S5UGK3)"
        ),
        organic=(
            "Apply Bacillus subtilis or Bacillus amyloliquefaciens bio-fungicides or fixed copper hydroxide "
            "(PubChem CID 164826, FRAC M01) when concentric target-ring lesions appear on lower leaves."
        ),
        chemical=(
            "Rotate true-fungal modes of action across FRAC 11 QoI (azoxystrobin, PubChem CID 3034285, monitoring "
            "for F129L resistance), FRAC 3 DMI (difenoconazole, PubChem CID 86173), and FRAC 7 SDHI "
            "(boscalid/fluopyram); never apply oomycete-only FRAC 40 CAAs (mandipropamid) or FRAC 21 QiIs (cyazofamid)."
        ),
        cultural=cultural,
    )


def _solanaceous_bacterial_spot_profile(code: str) -> Dict[str, str]:
    """Shared Xanthomonas bacterial spot profile for Bell Pepper and Tomato."""
    return _profile(
        code,
        pathogen="Xanthomonas euvesicatoria / X. perforans / X. vesicatoria / X. gardneri",
        kingdom_group="Bacteria (Gammaproteobacteria)",
        frac_irac_code="FRAC M01 (Copper bactericide) / FRAC P01 (SAR inducer)",
        target_site=(
            "Multi-site Cu2+ protein/membrane disruption (FRAC M01, PubChem CID 164826); "
            "salicylic-acid SAR pathway priming (FRAC P01 where labeled)"
        ),
        organic=(
            "Apply fixed copper hydroxide (PubChem CID 164826, FRAC M01) combined with "
            "Bacillus amyloliquefaciens bio-bactericide every 7–10 days during warm, rainy weather."
        ),
        chemical=(
            "True-fungal sterol/respiration fungicides do not control bacteria. Apply labeled fixed copper "
            "hydroxide (PubChem CID 164826) or acibenzolar-S-methyl (FRAC P01) where registered; do not rely "
            "on agricultural antibiotics or copper-mancozeb mixes where prohibited or compromised by resistance."
        ),
        cultural=(
            "Use hot-water-treated, pathogen-free certified seed and transplants, maintain a 2–3 year "
            "non-solanaceous crop rotation, switch to drip irrigation, and never work rows while foliage is wet."
        ),
        regulatory_note=(
            "Verify local registration, seasonal copper limits, PHI, REI, and PPE; avoid mancozeb and "
            "agricultural antibiotics (e.g., streptomycin/oxytetracycline) where banned or restricted."
        ),
    )


def _build_disease_profiles() -> Dict[str, Dict[str, str]]:
    """Construct the exact 38-class plant pathology and treatment advisory registry."""
    profiles: Dict[str, Dict[str, str]] = {
        "Apple___Apple_scab": _profile(
            "Apple___Apple_scab",
            pathogen="Venturia inaequalis",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC 3 (DMI) / FRAC 11 (QoI) / FRAC 7 (SDHI) / FRAC M04 / FRAC M02",
            target_site=(
                "Fungal sterol 14-alpha-demethylase (CYP51A1, UniProt Q9P330) in ergosterol biosynthesis "
                "and mitochondrial Complex III Qo site (Cytochrome b COB, UniProt O48334)"
            ),
            organic=(
                "Apply wettable sulfur (FRAC M02), lime sulfur, or low-rate fixed copper hydroxide "
                "(PubChem CID 164826, FRAC M01) from green tip through primary ascospore ejection windows "
                "(avoid sulfur above 30°C or on sulfur-sensitive cultivars)."
            ),
            chemical=(
                "Rotate FRAC 3 DMI fungicides (difenoconazole PubChem CID 86173 or myclobutanil PubChem CID 6336) "
                "with FRAC 11 QoI (azoxystrobin PubChem CID 3034285 or trifloxystrobin) or FRAC 7 SDHI, tank-mixed "
                "with multi-site captan (PubChem CID 8606, FRAC M04)."
            ),
            cultural=(
                "Shred, rake, or treat fallen autumn apple leaves with 5% urea to accelerate decomposition and "
                "reduce overwintering pseudothecia; prune for open canopy airflow and plant Rvi6 (Vf) resistant cultivars."
            ),
        ),
        "Apple___Black_rot": _profile(
            "Apple___Black_rot",
            pathogen="Botryosphaeria obtusa (syn. Diplodia seriata)",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC 11 (QoI) / FRAC 3 (DMI) / FRAC M04 / FRAC M02",
            target_site=(
                "Mitochondrial Complex III Qo site (cytochrome b) and fungal sterol 14-alpha-demethylase "
                "(CYP51) in ergosterol biosynthesis"
            ),
            organic=(
                "Prune out fire-blight-killed twigs and bark cankers during dormancy, remove all mummified fruit, "
                "and apply wettable sulfur (FRAC M02) or labeled copper hydroxide (PubChem CID 164826) at pre-bloom timings."
            ),
            chemical=(
                "Apply registered FRAC 11 QoI (trifloxystrobin or azoxystrobin PubChem CID 3034285) rotated with "
                "FRAC 3 DMI (difenoconazole PubChem CID 86173) and tank-mixed with captan (PubChem CID 8606, FRAC M04) "
                "from petal fall through summer cover sprays."
            ),
            cultural=(
                "Excise dead wood and sunken bark cankers 15–20 cm below discolored tissue, remove mummified fruit "
                "from trees and orchard floor, and control wood-boring insects."
            ),
        ),
        "Apple___Cedar_apple_rust": _profile(
            "Apple___Cedar_apple_rust",
            pathogen="Gymnosporangium juniperi-virginianae",
            kingdom_group="True Fungus (Basidiomycota)",
            frac_irac_code="FRAC 3 (DMI) / FRAC 11 (QoI) / FRAC 7 (SDHI) / FRAC M02",
            target_site=(
                "Fungal sterol 14-alpha-demethylase (CYP51) in ergosterol biosynthesis and mitochondrial "
                "Complex III Qo / Complex II SDH"
            ),
            organic=(
                "Apply wettable sulfur (FRAC M02) or neem oil protectively from pink bud through 2–3 weeks "
                "post-petal fall while juniper telial galls release basidiospores."
            ),
            chemical=(
                "Apply FRAC 3 DMI fungicides (myclobutanil PubChem CID 6336, difenoconazole PubChem CID 86173, "
                "or tebuconazole PubChem CID 86102) or FRAC 11/FRAC 7 premixes from tight cluster through petal fall; "
                "copper alone provides weak rust control."
            ),
            cultural=(
                "Remove winter telial galls from nearby eastern red cedar (Juniperus virginiana) before spring rains, "
                "separate apple blocks from wild junipers where feasible, and plant rust-resistant cultivars."
            ),
        ),
        "Apple___healthy": _healthy_profile(
            "Apple___healthy",
            "Maintain dormant pruning for light penetration, autumn leaf-litter sanitation, and weekly scouting from green tip through summer cover.",
        ),
        "Blueberry___healthy": _healthy_profile(
            "Blueberry___healthy",
            "Maintain acidic soil pH (4.5–5.5), pine-bark mulch, drip irrigation, and annual dormant removal of older canes.",
        ),
        "Cherry_(including_sour)___Powdery_mildew": _profile(
            "Cherry_(including_sour)___Powdery_mildew",
            pathogen="Podosphaera clandestina",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC 3 (DMI) / FRAC 11 (QoI) / FRAC 7 (SDHI) / FRAC NC / FRAC M02",
            target_site=(
                "Fungal sterol 14-alpha-demethylase (CYP51, cf. powdery mildew CYP51 UniProt O14442) and "
                "mitochondrial Complex III Qo / Complex II SDH"
            ),
            organic=(
                "Apply potassium bicarbonate, wettable sulfur (FRAC M02; verify cherry cultivar tolerance below 30°C), "
                "or horticultural mineral oil across both upper and lower leaf surfaces starting at shuck split."
            ),
            chemical=(
                "Rotate FRAC 3 DMI (myclobutanil PubChem CID 6336 or tebuconazole PubChem CID 86102), FRAC 11 QoI "
                "(azoxystrobin PubChem CID 3034285 or trifloxystrobin), and FRAC 7 SDHI (fluopyram/boscalid) to delay resistance."
            ),
            cultural=(
                "Prune water sprouts and dense interior shoots for sunlight and ventilation, avoid excessive nitrogen "
                "flush, and disk or compost overwintered leaf litter."
            ),
        ),
        "Cherry_(including_sour)___healthy": _healthy_profile(
            "Cherry_(including_sour)___healthy",
            "Prune for open vase/central-leader airflow, manage orchard floor weed competition, and inspect young shoots for early mildew or shot-hole.",
        ),
        "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": _profile(
            "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
            pathogen="Cercospora zeae-maydis",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC 11 (QoI) / FRAC 3 (DMI) / FRAC 7 (SDHI)",
            target_site=(
                "Fungal sterol 14-alpha-demethylase (CYP51, cf. Cercospora CYP51 UniProt G9HVA3) and "
                "mitochondrial Complex III Qo / Complex II SDH"
            ),
            organic=(
                "Rotate out of continuous maize, plant certified disease-free resistant hybrids, and use labeled "
                "Bacillus-based bio-fungicides on high-value sweet corn before silking."
            ),
            chemical=(
                "Apply dual-mode true-fungal premixes of FRAC 11 QoI (azoxystrobin PubChem CID 3034285) + FRAC 3 DMI "
                "(difenoconazole PubChem CID 86173 or tebuconazole PubChem CID 86102) or FRAC 7 SDHI between VT and R2 "
                "when lesions reach action thresholds; never apply oomycete-only FRAC 40/21 fungicides."
            ),
            cultural=(
                "Rotate maize with non-host broadleaf crops (e.g., soybean or legumes) for 1–2 seasons, incorporate or "
                "manage infested surface corn stover, and select hybrids with strong gray leaf spot tolerance."
            ),
        ),
        "Corn_(maize)___Common_rust_": _profile(
            "Corn_(maize)___Common_rust_",
            pathogen="Puccinia sorghi",
            kingdom_group="True Fungus (Basidiomycota)",
            frac_irac_code="FRAC 3 (DMI) / FRAC 11 (QoI) / FRAC 7 (SDHI)",
            target_site=(
                "Fungal sterol 14-alpha-demethylase (CYP51, UniProt A0A0L6V548) and mitochondrial Complex III Qo "
                "(Cytochrome b cytb, UniProt Q1ADE0)"
            ),
            organic=(
                "Plant Rp-resistant sweet/field corn hybrids and apply labeled wettable sulfur (FRAC M02) or neem-based "
                "sprays early on susceptible sweet corn if cool humid nights favor pustule buildup."
            ),
            chemical=(
                "Apply FRAC 3 DMI (tebuconazole PubChem CID 86102 or difenoconazole PubChem CID 86173) combined or rotated "
                "with FRAC 11 QoI (azoxystrobin PubChem CID 3034285) or FRAC 7 SDHI when early pustules cross economic thresholds."
            ),
            cultural=(
                "Select hybrids carrying Rp resistance genes, plant early to escape peak windborne urediniospore influx, "
                "and suppress nearby Oxalis spp. alternate hosts where practical."
            ),
        ),
        "Corn_(maize)___Northern_Leaf_Blight": _profile(
            "Corn_(maize)___Northern_Leaf_Blight",
            pathogen="Exserohilum turcicum (syn. Setosphaeria turcica)",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC 11 (QoI) + FRAC 3 (DMI) / FRAC 7 (SDHI)",
            target_site=(
                "Fungal mitochondrial Complex III Qo site (cytochrome bc1, cf. UniProt R0IQ09), Complex II succinate "
                "dehydrogenase (cf. UniProt R0KR56), and sterol 14-alpha-demethylase (CYP51)"
            ),
            organic=(
                "Plant resistant maize hybrids (Ht genes or polygenic resistance), manage overwintering maize residue, "
                "and apply labeled Bacillus subtilis bio-fungicides on high-value sweet corn prior to tasseling."
            ),
            chemical=(
                "Apply dual-mode true-fungal combinations of FRAC 11 QoI (azoxystrobin PubChem CID 3034285) + FRAC 3 DMI "
                "(difenoconazole PubChem CID 86173 or tebuconazole PubChem CID 86102) or FRAC 7 SDHI around VT–R1 when "
                "cigar-shaped lesions approach the ear leaf. Do NOT use oomycete-only FRAC 40 mandipropamid or FRAC 21 cyazofamid."
            ),
            cultural=(
                "Use resistant maize hybrids, rotate out of maize/Poaceae hosts into soybean or broadleaf crops for 1–2 seasons, "
                "and shred or incorporate surface maize residue where E. turcicum conidia overwinter."
            ),
        ),
        "Corn_(maize)___healthy": _healthy_profile(
            "Corn_(maize)___healthy",
            "Maintain Poaceae-to-broadleaf crop rotation (e.g., corn–soybean), balanced nitrogen split-timing, and routine ear-leaf scouting before VT.",
        ),
        "Grape___Black_rot": _profile(
            "Grape___Black_rot",
            pathogen="Guignardia bidwellii (syn. Phyllosticta ampelicida)",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC 3 (DMI) / FRAC 11 (QoI) / FRAC M04 / FRAC M02",
            target_site=(
                "Fungal sterol 14-alpha-demethylase (CYP51) and mitochondrial Complex III Qo site (cytochrome b)"
            ),
            organic=(
                "Remove all mummified berries during winter pruning and apply wettable sulfur (FRAC M02; verify Vitis "
                "cultivar safety) or fixed copper hydroxide (PubChem CID 164826, FRAC M01) preventively around pre-bloom."
            ),
            chemical=(
                "Apply FRAC 3 DMI (myclobutanil PubChem CID 6336, difenoconazole PubChem CID 86173, or tebuconazole "
                "PubChem CID 86102) rotated with FRAC 11 QoI (azoxystrobin PubChem CID 3034285) and tank-mixed with "
                "captan (PubChem CID 8606, FRAC M04) from 10–15 cm shoots through 4–5 weeks post-bloom."
            ),
            cultural=(
                "Sanitize and destroy all berry mummies, tendrils, and cane lesions during dormant pruning; tuck shoots "
                "and pull leaves around fruiting zones to accelerate drying."
            ),
        ),
        "Grape___Esca_(Black_Measles)": _profile(
            "Grape___Esca_(Black_Measles)",
            pathogen="Phaeomoniella chlamydospora / Phaeoacremonium minimum / Fomitiporia mediterranea",
            kingdom_group="True Fungus (Ascomycota / Basidiomycota wood-trunk complex)",
            frac_irac_code="Biological wound protectant (Trichoderma spp.) / Registered pruning-wound sealant",
            target_site=(
                "Xylem-colonizing fungal wood-decay complex (no curative foliar fungicide target; competitive "
                "colonization of pruning wounds by Trichoderma)"
            ),
            organic=(
                "Apply Trichoderma atroviride or Trichoderma asperellum wound protectants immediately onto fresh "
                "pruning cuts to competitively block vascular pathogen entry."
            ),
            chemical=(
                "No foliar fungicide reverses established Esca vascular wood rot. Seal and protect fresh pruning wounds "
                "promptly with labeled wound-protectant pastes/coatings and flag affected vines."
            ),
            cultural=(
                "Prune in late winter exclusively during dry weather (never before forecasted rain), minimize large cuts, "
                "perform remedial trunk renewal below necrotic vascular tissue, and burn infected cordons/wood."
            ),
        ),
        "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": _profile(
            "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
            pathogen="Pseudocercospora vitis (syn. Isariopsis clavispora)",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC M01 (Copper) / FRAC 3 (DMI) / FRAC 11 (QoI)",
            target_site=(
                "Multi-site Cu2+ thiol/enzyme disruption (PubChem CID 164826); fungal sterol 14-alpha-demethylase "
                "(CYP51) and mitochondrial Complex III Qo site (cytochrome b)"
            ),
            organic=(
                "Apply fixed copper hydroxide (PubChem CID 164826, FRAC M01) or Bacillus subtilis bio-fungicides "
                "preventively during warm, humid mid-to-late summer vineyard conditions."
            ),
            chemical=(
                "Rotate FRAC 3 DMI (difenoconazole PubChem CID 86173 or tebuconazole PubChem CID 86102) with FRAC 11 QoI "
                "(azoxystrobin PubChem CID 3034285) or copper protectants. Do NOT use oomycete-only FRAC 40 mandipropamid "
                "or FRAC 21 cyazofamid, and note grape is a perennial vineyard crop (do not prescribe annual crop rotation)."
            ),
            cultural=(
                "Maintain perennial vineyard canopy airflow through shoot positioning and leaf thinning, perform dormant "
                "sanitation by shredding or removing fallen infected leaves, and avoid overhead irrigation."
            ),
        ),
        "Grape___healthy": _healthy_profile(
            "Grape___healthy",
            "Maintain open trellis canopy airflow, winter dormant spur/cane sanitation, and drip irrigation tailored to vineyard soil moisture.",
        ),
        "Orange___Haunglongbing_(Citrus_greening)": _profile(
            "Orange___Haunglongbing_(Citrus_greening)",
            pathogen="Candidatus Liberibacter asiaticus (vectored by Diaphorina citri)",
            kingdom_group="Bacteria (Alphaproteobacteria)",
            frac_irac_code="IRAC 28 / IRAC 4D / IRAC 23 (Vector ACP control; no curative bactericide)",
            target_site=(
                "Phloem-limited bacterium (no curative foliar bactericide); vector sprays target Asian citrus psyllid "
                "(Diaphorina citri) ryanodine, nicotinic, or acetyl-CoA carboxylase sites"
            ),
            organic=(
                "No chemical or organic spray cures HLB. Suppress Asian citrus psyllid (Diaphorina citri) vectors on "
                "young flush with kaolin clay particle films, horticultural oils, and Tamarixia radiata biological control."
            ),
            chemical=(
                "Fungicides do not affect HLB. Coordinate area-wide quarantine psyllid control using labeled selective "
                "insecticides (e.g., IRAC 28 cyantraniliprole or IRAC 4D flupyradifurone outside bloom) combined with "
                "targeted foliar Zn, Mn, and Fe micronutrient nutrition to sustain tree vigor."
            ),
            cultural=(
                "Plant certified HLB-free screened-nursery trees, scout tender flush weekly for psyllids, comply strictly "
                "with regional citrus quarantine and infected-tree removal rules, and maintain perimeter windbreaks."
            ),
            regulatory_note=(
                "Mandatory citrus quarantine compliance applies in HLB-regulated zones; verify local registration, "
                "pollinator-protection bloom restrictions, PHI, PPE, and avoid banned actives (e.g., imidacloprid or "
                "unauthorized antibiotic injections where prohibited)."
            ),
        ),
        "Peach___Bacterial_spot": _profile(
            "Peach___Bacterial_spot",
            pathogen="Xanthomonas arboricola pv. pruni",
            kingdom_group="Bacteria (Gammaproteobacteria)",
            frac_irac_code="FRAC M01 (Copper bactericide)",
            target_site="Multi-site Cu2+ protein/membrane disruption (FRAC M01, PubChem CID 164826)",
            organic=(
                "Apply fixed copper hydroxide (PubChem CID 164826, FRAC M01) at dormant/delayed-dormant timings and "
                "low-rate copper or Bacillus amyloliquefaciens bio-bactericides early in wet spring weather (high copper "
                "rates on peach leaves cause phytotoxic shot-hole)."
            ),
            chemical=(
                "True-fungal fungicides are ineffective against bacteria. Use labeled fixed copper hydroxide "
                "(PubChem CID 164826) at crop-safe foliar/dormant rates per regional stone-fruit guidelines; avoid "
                "mancozeb mixes and agricultural antibiotics (e.g., oxytetracycline/streptomycin) where prohibited."
            ),
            cultural=(
                "Plant bacterial-spot-resistant peach cultivars, avoid wind-exposed sandy sites that cause leaf abrasion, "
                "prune for rapid canopy drying, and maintain balanced nitrogen nutrition."
            ),
            regulatory_note=(
                "Verify local stone-fruit copper phytotoxicity tolerances, seasonal copper caps, PHI, REI, and PPE; "
                "avoid mancozeb and agricultural antibiotics where banned or restricted."
            ),
        ),
        "Peach___healthy": _healthy_profile(
            "Peach___healthy",
            "Maintain open-center pruning for sunlight and rapid dew drying, control groundcover weeds, and monitor spring shoots for peach leaf curl or bacterial spot.",
        ),
        "Pepper,_bell___Bacterial_spot": _solanaceous_bacterial_spot_profile("Pepper,_bell___Bacterial_spot"),
        "Pepper,_bell___healthy": _healthy_profile(
            "Pepper,_bell___healthy",
            "Use 2–3 year non-solanaceous crop rotation, drip irrigation with mulch, and weekly lower-leaf scouting for bacterial or thrips damage.",
        ),
        "Potato___Early_blight": _early_blight_profile(
            "Potato___Early_blight",
            "Rotate out of Solanaceae for 2–3 years, maintain adequate nitrogen/potassium fertility to prevent premature senescence, bury/remove haulms, and irrigate early in the day.",
        ),
        "Potato___Late_blight": _late_blight_profile(
            "Potato___Late_blight",
            "Maintain a 3-year non-solanaceous crop rotation, plant certified blight-free seed tubers, hill soil well to protect developing tubers from sporangia, destroy cull piles/volunteers, and desiccate vines prior to harvest.",
        ),
        "Potato___healthy": _healthy_profile(
            "Potato___healthy",
            "Use certified disease-free seed tubers, maintain 3-year non-solanaceous crop rotation, hill rows properly, and scout continuously during cool humid blight-favorable weather.",
        ),
        "Raspberry___healthy": _healthy_profile(
            "Raspberry___healthy",
            "Remove spent floricanes promptly after harvest, thin primocanes for trellis airflow, irrigate at the root zone, and maintain well-drained raised beds.",
        ),
        "Soybean___healthy": _healthy_profile(
            "Soybean___healthy",
            "Rotate soybean with Poaceae crops (e.g., maize/wheat), verify healthy Bradyrhizobium root nodulation, and scout mid-canopy leaves through R1–R5.",
        ),
        "Squash___Powdery_mildew": _profile(
            "Squash___Powdery_mildew",
            pathogen="Podosphaera xanthii / Erysiphe cichoracearum",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC 3 (DMI) / FRAC 7 (SDHI) / FRAC U06 / FRAC NC / FRAC M02",
            target_site=(
                "Fungal sterol 14-alpha-demethylase (CYP51, cf. UniProt O14442) and mitochondrial Complex II "
                "succinate dehydrogenase (SDH)"
            ),
            organic=(
                "Apply potassium bicarbonate, wettable sulfur (FRAC M02; verify cucurbit cultivar safety below 30°C), "
                "or horticultural/neem oil thoroughly across both upper and lower leaf surfaces at first colony detection."
            ),
            chemical=(
                "Rotate FRAC 3 DMI (myclobutanil PubChem CID 6336 or difenoconazole PubChem CID 86173), FRAC 7 SDHI "
                "(boscalid/fluopyram), and FRAC U06 (cyflufenamid); verify regional QoI (FRAC 11) resistance before use "
                "in cucurbit powdery mildew."
            ),
            cultural=(
                "Select powdery-mildew-resistant (PMR) squash varieties, widen spacing for full sunlight and airflow, "
                "avoid excess nitrogen flush, and destroy spent vines promptly after harvest."
            ),
        ),
        "Strawberry___Leaf_scorch": _profile(
            "Strawberry___Leaf_scorch",
            pathogen="Diplocarpon earlianum",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC M04 / FRAC 3 (DMI) / FRAC 11 (QoI) / FRAC M01",
            target_site=(
                "Multi-site thiol inactivation (captan PubChem CID 8606 / copper PubChem CID 164826); "
                "fungal CYP51 (FRAC 3) and Complex III Qo (FRAC 11)"
            ),
            organic=(
                "Apply fixed copper hydroxide (PubChem CID 164826, FRAC M01) or Bacillus bio-fungicides during early "
                "spring leaf expansion and post-harvest bed renovation."
            ),
            chemical=(
                "Apply registered captan (PubChem CID 8606, FRAC M04) rotated with FRAC 3 DMI (myclobutanil PubChem CID 6336) "
                "or FRAC 11 QoI (azoxystrobin PubChem CID 3034285) at labeled spring/post-renovation timings."
            ),
            cultural=(
                "Plant certified pathogen-free plugs, mow and remove old infected foliage at post-harvest renovation, "
                "avoid dense matted beds, and use drip irrigation with straw mulch."
            ),
        ),
        "Strawberry___healthy": _healthy_profile(
            "Strawberry___healthy",
            "Maintain raised-bed drainage, clean straw mulch to suppress rain-splash, drip irrigation, and post-harvest foliage renovation.",
        ),
        "Tomato___Bacterial_spot": _solanaceous_bacterial_spot_profile("Tomato___Bacterial_spot"),
        "Tomato___Early_blight": _early_blight_profile(
            "Tomato___Early_blight",
            "Stake/trellis and mulch tomatoes to block soil splash, prune lower senescing leaves, rotate 2–3 years out of Solanaceae, and irrigate at the root zone.",
        ),
        "Tomato___Late_blight": _late_blight_profile(
            "Tomato___Late_blight",
            "Maintain a 3-year non-solanaceous crop rotation (away from tomato, potato, pepper, and nightshades), space staked/trellised rows for rapid drying, eliminate volunteer potatoes/tomatoes, and irrigate at the root zone.",
        ),
        "Tomato___Leaf_Mold": _profile(
            "Tomato___Leaf_Mold",
            pathogen="Passalora fulva (syn. Fulvia fulva / Cladosporium fulvum)",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC 3 (DMI) / FRAC 7 (SDHI) / FRAC 11 (QoI) / FRAC M01",
            target_site=(
                "Fungal sterol 14-alpha-demethylase (CYP51), Complex II succinate dehydrogenase (SDH), "
                "and mitochondrial Complex III Qo site (cytochrome b)"
            ),
            organic=(
                "Lower greenhouse/high-tunnel relative humidity below 85% via venting and air circulation, prune lower "
                "foliage, and apply fixed copper hydroxide (PubChem CID 164826) or Bacillus subtilis bio-fungicides."
            ),
            chemical=(
                "Rotate FRAC 3 DMI (difenoconazole PubChem CID 86173), FRAC 7 SDHI, and FRAC 11 QoI (azoxystrobin "
                "PubChem CID 3034285) strictly following greenhouse/field label allowances."
            ),
            cultural=(
                "Grow Cf-gene resistant tomato cultivars, maximize greenhouse/tunnel cross-ventilation and spacing, "
                "sanitize structures between crops, and irrigate early in the morning at the soil line."
            ),
        ),
        "Tomato___Septoria_leaf_spot": _profile(
            "Tomato___Septoria_leaf_spot",
            pathogen="Septoria lycopersici",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC 3 (DMI) / FRAC 11 (QoI) / FRAC 7 (SDHI) / FRAC M01",
            target_site=(
                "Fungal sterol 14-alpha-demethylase (CYP51), mitochondrial Complex III Qo (cytochrome b), "
                "and Complex II succinate dehydrogenase (SDH)"
            ),
            organic=(
                "Apply fixed copper hydroxide (PubChem CID 164826, FRAC M01) or Bacillus subtilis bio-fungicides "
                "preventively on a 7–10 day wet-weather schedule; prune the lowest 30 cm of foliage and mulch soil."
            ),
            chemical=(
                "Rotate FRAC 3 DMI (difenoconazole PubChem CID 86173) with FRAC 11 QoI (azoxystrobin PubChem CID 3034285) "
                "or FRAC 7 SDHI protectively before pycnidiospores spread upward."
            ),
            cultural=(
                "Rotate away from Solanaceae for 2–3 years, remove solanaceous weeds (horsenettle/nightshade), stake and "
                "mulch plants to block rain-splash inoculum, and sanitize cages/stakes between seasons."
            ),
        ),
        "Tomato___Spider_mites Two-spotted_spider_mite": _profile(
            "Tomato___Spider_mites Two-spotted_spider_mite",
            pathogen="Tetranychus urticae (Two-spotted spider mite)",
            kingdom_group="Arachnid (Acari: Tetranychidae)",
            frac_irac_code="IRAC 6 (Avermectin) / IRAC 20D (Bifenazate)",
            target_site=(
                "Arachnid glutamate-gated chloride channels (GluCl3/4/5, UniProt H9U2V6 / H9U2V7 / H9U2V8) for IRAC 6; "
                "mitochondrial Complex III Qo site (Cytochrome b CYTB, UniProt A0A075X8G6) for IRAC 20D"
            ),
            organic=(
                "Release predatory mites (Phytoseiulus persimilis or Neoseiulus californicus) before heavy webbing forms, "
                "and spray potassium salts of fatty acids or horticultural oil thoroughly onto leaf undersides."
            ),
            chemical=(
                "Do not apply fungicides. Use a labeled miticide/acaricide rotating IRAC modes of action: e.g., IRAC 6 "
                "abamectin (PubChem CID 9920327, targeting T. urticae GluCl) alternated with IRAC 20D bifenazate "
                "(PubChem CID 176879, targeting Complex III cytochrome b Qo)."
            ),
            cultural=(
                "Reduce dust on foliage, prevent plant drought/heat stress, conserve natural predatory mites by avoiding "
                "broad-spectrum pyrethroids/neonicotinoids, and remove heavily webbed hot-spot leaves."
            ),
            regulatory_note=(
                "Verify local miticide registration, pollinator/beneficial-arthropod toxicity precautions, PHI, REI, and PPE; "
                "avoid broad-spectrum restricted chemicals (e.g., imidacloprid, chlorothalonil, mancozeb) that flare mite outbreaks."
            ),
        ),
        "Tomato___Target_Spot": _profile(
            "Tomato___Target_Spot",
            pathogen="Corynespora cassiicola",
            kingdom_group="True Fungus (Ascomycota)",
            frac_irac_code="FRAC 3 (DMI) / FRAC 7 (SDHI) / FRAC 11 (QoI — G143A resistance alert) / FRAC M01",
            target_site=(
                "Fungal sterol 14-alpha-demethylase (CYP51) and Complex II succinate dehydrogenase (SDH); "
                "note documented QoI (G143A) resistance in C. cassiicola populations"
            ),
            organic=(
                "Open canopy airflow via lower-leaf pruning when dry, mulch beds, and apply fixed copper hydroxide "
                "(PubChem CID 164826, FRAC M01) or Bacillus amyloliquefaciens bio-fungicides preventively."
            ),
            chemical=(
                "Prefer FRAC 3 DMI (difenoconazole PubChem CID 86173) rotated with labeled FRAC 7 SDHI or FRAC 9/12 "
                "actives; avoid relying solely on FRAC 11 QoIs (azoxystrobin) due to widespread C. cassiicola G143A resistance."
            ),
            cultural=(
                "Space staked/trellised tomatoes generously, avoid prolonged leaf wetness and excessive nitrogen, rotate "
                "2–3 years away from Solanaceae and susceptible cucurbits/soybean, and destroy post-harvest debris."
            ),
        ),
        "Tomato___Tomato_Yellow_Leaf_Curl_Virus": _profile(
            "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
            pathogen="Tomato yellow leaf curl virus (TYLCV, Begomovirus; vectored by Bemisia tabaci)",
            kingdom_group="Virus (ssDNA Geminiviridae)",
            frac_irac_code="IRAC 9B / IRAC 23 / IRAC 28 (Whitefly vector management only; no viricide)",
            target_site=(
                "No curative viral target; vector control targets Bemisia tabaci (silverleaf whitefly) "
                "chordotonal, lipid biosynthesis, or ryanodine receptors"
            ),
            organic=(
                "Viruses cannot be cured chemically; rogue and bag infected plants immediately to halt spread. "
                "Suppress Bemisia tabaci whitefly vectors using insecticidal soap, neem oil, or Beauveria bassiana."
            ),
            chemical=(
                "Fungicides are ineffective against viruses. Apply selective labeled whitefly vector insecticides "
                "(e.g., IRAC 9B pymetrozine/flonicamid or IRAC 23 spirotetramat per local guidelines) only when "
                "Bemisia tabaci pressure exceeds action thresholds."
            ),
            cultural=(
                "Plant Ty-gene TYLCV-resistant tomato varieties and certified virus-free transplants, install UV-reflective "
                "silver mulches or 50-mesh insect-exclusion netting, and maintain a tomato-free host break."
            ),
            regulatory_note=(
                "No chemical cures TYLCV; verify local vector-insecticide registration, pollinator protections, PHI, REI, "
                "and PPE, and avoid imidacloprid or other neonicotinoids where banned or restricted."
            ),
        ),
        "Tomato___Tomato_mosaic_virus": _profile(
            "Tomato___Tomato_mosaic_virus",
            pathogen="Tomato mosaic virus (ToMV, Tobamovirus; mechanically & seed-transmitted)",
            kingdom_group="Virus (ssRNA Virgaviridae)",
            frac_irac_code="None (Sanitation & resistant genetics only; no fungicide or insecticide)",
            target_site="No chemical or insect-vector target (stable virion capsid spread via sap contact and seed coats)",
            organic=(
                "No organic or chemical spray cures ToMV, and vector sprays are unnecessary because ToMV is contact- and "
                "seed-transmitted rather than insect-vectored. Immediately rogue and bag infected plants without brushing neighbors."
            ),
            chemical=(
                "Fungicides and insecticides are ineffective against Tomato mosaic virus because ToMV spreads mechanically "
                "on hands, tools, and seed rather than by insect vectors. Disinfect pruning tools, stakes, and hands between "
                "plants using 10% non-fat skim milk solution or 10% trisodium phosphate (TSP)."
            ),
            cultural=(
                "Grow Tm-2^2 resistant tomato varieties from certified ToMV-tested/TSP-treated seed, wash hands thoroughly "
                "(especially after touching tobacco products), sanitize tools with 10% skim milk or TSP, and remove infected roots and debris."
            ),
            regulatory_note=(
                "Do not apply fungicides or insecticides for ToMV; follow label PPE and disposal guidance when using "
                "trisodium phosphate (TSP) or virucidal tool-disinfection solutions."
            ),
        ),
        "Tomato___healthy": _healthy_profile(
            "Tomato___healthy",
            "Maintain trellised canopy airflow, straw/plastic mulch against soil splash, drip irrigation, and 2–3 year non-solanaceous crop rotation.",
        ),
    }
    return profiles


DISEASE_PROFILES_38: Dict[str, Dict[str, str]] = _build_disease_profiles()

# Preserved public symbol: exact 38-class tuple of (disease_code, {organic, chemical, cultural})
TREATMENT_ADVISORY: Tuple[Tuple[str, Dict[str, str]], ...] = tuple(
    (
        code,
        {
            "organic": profile["organic"],
            "chemical": profile["chemical"],
            "cultural": profile["cultural"],
        },
    )
    for code, profile in DISEASE_PROFILES_38.items()
)

_FALLBACK_PROFILE: Dict[str, str] = {
    "display_name": "Unknown Condition",
    "crop": "Unknown",
    "botanical_family": "Unknown",
    "pathogen": "Unverified (Inspect symptom morphology before treatment)",
    "kingdom_group": "Unknown",
    "frac_irac_code": "Consult local agricultural extension",
    "target_site": "Unverified",
    "organic": (
        "Remove symptomatic leaves manually, sanitize shears with 70% alcohol or 10% skim milk, "
        "and apply broad-spectrum bio-fungicide only if fungal symptoms are confirmed."
    ),
    "chemical": "Consult local agricultural extension services for crop-specific registered treatment before spraying.",
    "cultural": "Isolate severely affected plants, avoid overhead watering, and improve canopy airflow.",
    "regulatory_note": _STANDARD_REGULATORY_NOTE,
}


def get_disease_profile(disease_code: str) -> Dict[str, str]:
    """Return the exact structured pathology and treatment profile for a disease code."""
    profile = DISEASE_PROFILES_38.get(disease_code)
    if profile is not None:
        return dict(profile)
    fallback = dict(_FALLBACK_PROFILE)
    fallback["display_name"] = format_disease_display_name(disease_code)
    return fallback


def get_treatment_for_disease(disease_code: str) -> Dict[str, str]:
    """Return pathogen-appropriate organic, chemical, cultural, and structured advisory fields."""
    return get_disease_profile(disease_code)


def build_taxonomy_bundle() -> Dict[str, Any]:
    """Build a JSON-serializable taxonomy and advisory bundle mirroring Python 1:1."""
    return {
        "CLASSES_38": list(CLASSES_38),
        "CROPS_14": list(CROPS_14),
        "BOTANICAL_FAMILIES_8": list(BOTANICAL_FAMILIES_8),
        "CROP_TO_BOTANICAL_FAMILY": dict(CROP_TO_BOTANICAL_FAMILY),
        "PLANTDOC_TO_PV_MAP": dict(PLANTDOC_TO_PV_MAP),
        "DISEASE_PROFILES_38": {
            code: dict(profile) for code, profile in DISEASE_PROFILES_38.items()
        },
    }


def export_taxonomy_bundle(
    output_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Export the canonical taxonomy and advisory bundle to JSON for frontend parity."""
    target = (
        Path(output_path)
        if output_path is not None
        else Path(__file__).with_name("taxonomy_bundle.json")
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = build_taxonomy_bundle()
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


if __name__ == "__main__":
    exported_path = export_taxonomy_bundle()
    print(f"Exported taxonomy bundle ({len(CLASSES_38)} classes) -> {exported_path}")
