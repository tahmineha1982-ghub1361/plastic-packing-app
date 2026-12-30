import streamlit as st
import plotly.graph_objects as go
import numpy as np
import cv2
from itertools import permutations
from PIL import Image
import base64
from io import BytesIO

st.set_page_config(page_title="بهینه‌ساز چیدمان قطعات پلاستیکی (با OpenCV)", layout="wide")

st.title("📦 سیستم هوشمند بهینه‌سازی چیدمان و تحلیل تصویر قطعه (OpenCV)")

# مشخصات ظروف (ابعاد داخلی به میلی‌متر)
CONTAINERS = {
    "سبد پلاستیکی مشکی (57x37x28 cm)": {
        "type": "crate",
        "dims": (570, 370, 280),
        "max_weight": 10.0,
        "frame_color": "#1E1E1E",
        "label": "سبد پلاستیکی (57*37*28)"
    },
    "باکس پالت فلزی توری (110x90x80 cm)": {
        "type": "pallet",
        "dims": (1100, 900, 800),
        "max_weight": 150.0,
        "frame_color": "#606B73",
        "label": "باکس پالت فلزی (110*90*80)"
    }
}

# ================= تابع پردازش تصویر با OpenCV =================
def analyze_part_image_opencv(uploaded_file):
    """تشخیص محدوده قطعه (Bounding Box) و نسبت ابعاد با OpenCV"""
    if uploaded_file is None:
        return None
    
    # خواندن تصویر برای OpenCV
    file_bytes = np.asarray(bytearray(uploaded_file.getvalue()), dtype=np.uint8)
    img_bgr = cv2.imdecode(file_bytes, 1)
    if img_bgr is None:
        return None

    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(img_gray, (5, 5), 0)
    # تشخیص لبه و کانتور اصلی
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    annotated_img = img_bgr.copy()
    aspect_ratio = 1.0
    solidity = 1.0
    suggested_orientation = "خوابیده (افقی روی بزرگ‌ترین سطح)"
    suggested_nesting = "ندارد (تکی چیده شود)"

    if contours:
        # انتخاب بزرگ‌ترین کانتور به عنوان قطعه اصلی
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        
        if area > 500:
            x, y, w, h = cv2.boundingRect(largest_contour)
            cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (0, 200, 0), 3)
            cv2.drawContours(annotated_img, [largest_contour], -1, (255, 100, 0), 2)
            
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            hull = cv2.convexHull(largest_contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 1.0

            # پیشنهاد هوشمند بر اساس نسبت ابعاد و شکل هندسی
            if aspect_ratio > 2.2:
                suggested_orientation = "خوابیده (برای پایداری بیشتر قطعه کشیده)"
            elif aspect_ratio < 1.3 and solidity < 0.85:
                suggested_orientation = "جفت‌شده (روی هم یا روبروی هم)"
                suggested_nesting = "جفت شدن (2 قطعه)"
            else:
                suggested_orientation = "ایستاده (برای کاهش سطح تماس و خط و خش)"

    # تبدیل BGR به RGB برای نمایش در Streamlit
    annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    return {
        "annotated_image": annotated_rgb,
        "aspect_ratio": round(aspect_ratio, 2),
        "solidity": round(solidity, 2),
        "suggested_orientation": suggested_orientation,
        "suggested_nesting": suggested_nesting
    }

# ================= توابع محاسبه چیدمان و رسم سه‌بعدی =================
def calculate_optimal_packing(part_dims, part_weight, container_dims, max_weight, divider_thick, bag_margin=0.0, parts_per_unit=1):
    cL, cW, cH = container_dims
    usable_L = cL - 2 * divider_thick
    usable_W = cW - 2 * divider_thick
    usable_H = cH - divider_thick

    best_result = {
        "count": 0, "nx": 0, "ny": 0, "nz": 0,
        "p_dims": part_dims, "limited_by_weight": False,
        "volume_count": 0, "weight_count": 0,
        "parts_per_unit": parts_per_unit
    }

    orientations = set(permutations(part_dims))
    for orient in orientations:
        pL, pW, pH = orient
        eff_L = pL + bag_margin
        eff_W = pW + bag_margin
        eff_H = pH + bag_margin

        nx = int((usable_L + divider_thick) // (eff_L + divider_thick)) if (eff_L + divider_thick) > 0 else 0
        ny = int((usable_W + divider_thick) // (eff_W + divider_thick)) if (eff_W + divider_thick) > 0 else 0
        nz = int((usable_H) // (eff_H + divider_thick)) if (eff_H + divider_thick) > 0 else 0

        nx, ny, nz = max(0, nx), max(0, ny), max(0, nz)
        vol_count = nx * ny * nz * parts_per_unit

        if vol_count > best_result["volume_count"]:
            weight_count = int(max_weight // part_weight) if part_weight > 0 else vol_count
            actual_count = min(vol_count, weight_count)
            best_result = {
                "count": actual_count,
                "nx": nx, "ny": ny, "nz": nz,
                "p_dims": orient,
                "limited_by_weight": weight_count < vol_count,
                "volume_count": vol_count,
                "weight_count": weight_count,
                "parts_per_unit": parts_per_unit
            }
    return best_result

def create_cuboid_mesh(x, y, z, dx, dy, dz, color, name="", opacity=0.85):
    xx = [x, x+dx, x+dx, x, x, x+dx, x+dx, x]
    yy = [y, y, y+dy, y+dy, y, y, y+dy, y+dy]
    zz = [z, z, z, z, z+dz, z+dz, z+dz, z+dz]
    i = [7, 0, 0, 0, 4, 4, 6, 6, 4, 0, 3, 2]
    j = [3, 4, 1, 2, 5, 6, 5, 2, 0, 1, 6, 3]
    k = [0, 7, 2, 3, 6, 7, 1, 1, 5, 5, 7, 6]
    return go.Mesh3d(
        x=xx, y=yy, z=zz, i=i, j=j, k=k,
        color=color, opacity=opacity, name=name,
        flatshading=True, hoverinfo='name'
    )

def draw_wireframe_box(fig, x, y, z, dx, dy, dz, color, width=5):
    edges = [
        ([x, x+dx], [y, y], [z, z]), ([x+dx, x+dx], [y, y+dy], [z, z]),
        ([x+dx, x], [y+dy, y+dy], [z, z]), ([x, x], [y+dy, y], [z, z]),
        ([x, x+dx], [y, y], [z+dz, z+dz]), ([x+dx, x+dx], [y, y+dy], [z+dz, z+dz]),
        ([x+dx, x], [y+dy, y+dy], [z+dz, z+dz]), ([x, x], [y+dy, y], [z+dz, z+dz]),
        ([x, x], [y, y], [z, z+dz]), ([x+dx, x+dx], [y, y], [z, z+dz]),
        ([x+dx, x+dx], [y+dy, y+dy], [z, z+dz]), ([x, x], [y+dy, y+dy], [z, z+dz]),
    ]
    for xs, ys, zs in edges:
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs, mode='lines',
            line=dict(color=color, width=width),
            hoverinfo='skip', showlegend=False
        ))

def draw_container_visual(fig, container_info, divider_thick, divider_color):
    cL, cW, cH = container_info["dims"]
    if container_info["type"] == "pallet":
        draw_wireframe_box(fig, 0, 0, 0, cL, cW, cH, color=container_info["frame_color"], width=8)
        if divider_thick > 0:
            t = max(divider_thick, 3.0)
            fig.add_trace(create_cuboid_mesh(0, cW-t, 0, cL, t, cH, color=divider_color, opacity=0.45, name="کارتن لایی پشت"))
            fig.add_trace(create_cuboid_mesh(0, 0, 0, t, cW, cH, color=divider_color, opacity=0.45, name="کارتن لایی چپ"))
            fig.add_trace(create_cuboid_mesh(cL-t, 0, 0, t, cW, cH, color=divider_color, opacity=0.45, name="کارتن لایی راست"))
            fig.add_trace(create_cuboid_mesh(0, 0, 0, cL, t, cH*0.55, color=divider_color, opacity=0.25, name="کارتن لایی جلو"))
    else:
        draw_wireframe_box(fig, 0, 0, 0, cL, cW, cH, color=container_info["frame_color"], width=6)
        fig.add_trace(create_cuboid_mesh(0, 0, 0, cL, cW, cH, color="#2C2C2C", opacity=0.14, name="بدنه سبد مشکی"))

def image_to_base64(uploaded_file):
    if uploaded_file is None:
        return None
    img = Image.open(uploaded_file)
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()

# ================= سایدبار: ورود اطلاعات =================
st.sidebar.header("📝 اطلاعات فرم و مشخصات قطعه")

with st.sidebar.expander("1. آپلود و پردازش تصویر قطعه (OpenCV)", expanded=True):
    uploaded_img = st.file_uploader("آپلود عکس قطعه (jpg, png, jpeg)", type=["jpg", "png", "jpeg"])
    cv_analysis = analyze_part_image_opencv(uploaded_img)
    if cv_analysis:
        st.image(cv_analysis["annotated_image"], caption="تحلیل OpenCV (کادر سبز: Bounding Box)", use_container_width=True)
        st.caption(f"نسبت طول به عرض: **{cv_analysis['aspect_ratio']}** | ضریب توپری (Solidity): **{cv_analysis['solidity']}**")
        st.success(f"پیشنهاد جهت قرارگیری: {cv_analysis['suggested_orientation']}")

with st.sidebar.expander("2. قابلیت جفت شدن و سطوح حساس", expanded=True):
    nesting_options = ["ندارد (تکی چیده شود)", "جفت شدن (2 قطعه)", "تودرتو (Nesting)"]
    nesting_default = nesting_options.index(cv_analysis["suggested_nesting"]) if (cv_analysis and cv_analysis["suggested_nesting"] in nesting_options) else 1
    nesting_mode = st.selectbox("قابلیت جفت شدن یا تودرتو (Nesting):", nesting_options, index=nesting_default)
    
    if nesting_mode == "جفت شدن (2 قطعه)":
        parts_per_unit = st.number_input("تعداد قطعه در هر جفت/دسته:", min_value=2, max_value=20, value=2)
    else:
        parts_per_unit = 1

    sensitive_surface = st.selectbox(
        "کدام سطح حساس (رنگ/چاپ) نباید تماس مستقیم داشته باشد؟",
        [
            "سطح رویی (نما / چاپ‌دار / رنگ‌شده)",
            "سطح پشتی",
            "سطوح جانبی (دور تا دور)",
            "تمام سطوح حساس هستند (نیاز به کاور/لایی کامل)"
        ]
    )

    orientation_options = [
        "ایستاده (برای کاهش سطح تماس و خط و خش)",
        "خوابیده (افقی روی بزرگ‌ترین سطح)",
        "جفت‌شده (روی هم یا روبروی هم)",
        "بهینه‌ترین چرخش خودکار (بر اساس فضا)"
    ]
    best_orientation = st.selectbox("بهترین جهت قرارگیری جهت کمترین خط و خش:", orientation_options, index=2 if nesting_mode=="جفت شدن (2 قطعه)" else 0)

with st.sidebar.expander("3. مشخصات شناسایی قطعه و قالب", expanded=False):
    product_name = st.text_input("نام محصول (Product Name)", value="VC-505,606")
    mold_code = st.text_input("کد قالب", value="46101620")
    part_name = st.text_input("نام قطعه", value="SWITCH PEDAL")
    part_code = st.text_input("کد قطعه", value="16100742")
    material_info = st.text_input("نام و کد مواد", value="ABS RESIN-WHITE (21000021)")
    masterbatch_code = st.text_input("کد مستربچ", value="")
    semi_finished_name = st.text_input("نام قطعات نیم‌ساخت", value="")
    priority_num = st.number_input("اولویت چیدمان", min_value=1, max_value=10, value=1)

with st.sidebar.expander("4. نکات کیفی", expanded=False):
    quality_notes = st.text_area(
        "متن نکات کیفی (هر مورد در یک خط):",
        value=(
            "سطوح اصلی قطعات تولیدی فاقد موج و مکش و مواد سردی و خراش و سایه و اثر پران باشد.\n"
            "تمام ریب‌ها، دیواره‌ها و زبانه‌های قطعات تولیدی کامل پر شده باشد.\n"
            "در صورت وجود پلیسه در لبه‌های حاده‌های قطعات تولیدی، پلیسه گیری انجام شود.\n"
            "دیواره‌ها و حاره‌های قطعات تولیدی از نظر نداشتن ترک و شکستگی مورد کنترل قرار گیرند."
        ),
        height=130
    )

with st.sidebar.expander("5. فرآیند، ظرف، ابعاد و لایی", expanded=True):
    process_type = st.selectbox("مرحله فرآیند قطعه:", ["تزریق ساده / چاپ‌دار", "رنگ‌شده (خط رنگ)"])
    if process_type == "رنگ‌شده (خط رنگ)":
        available_containers = ["سبد پلاستیکی مشکی (57x37x28 cm)"]
        st.warning("⚠️ برای قطعات خط رنگ، فقط سبد پلاستیکی مجاز است.")
    else:
        available_containers = list(CONTAINERS.keys())

    selected_container_name = st.selectbox("انتخاب ظرف بسته‌بندی:", available_containers)
    container_info = CONTAINERS[selected_container_name]

    part_L = st.number_input("طول قطعه/جفت (mm)", min_value=5.0, max_value=1090.0, value=180.0, step=5.0)
    part_W = st.number_input("عرض قطعه/جفت (mm)", min_value=5.0, max_value=890.0, value=50.0, step=5.0)
    part_H = st.number_input("ارتفاع قطعه/جفت (mm)", min_value=5.0, max_value=790.0, value=40.0, step=5.0)
    part_weight_g = st.number_input("وزن هر قطعه تکی (گرم)", min_value=1.0, max_value=50000.0, value=35.0, step=5.0)
    part_weight_kg = part_weight_g / 1000.0

    part_color_choice = st.radio("رنگ قطعه در شبیه‌سازی:", ["سفید (ABS سفید)", "مشکی (ABS/PC مشکی)"])
    part_hex_color = "#F0F0F0" if "سفید" in part_color_choice else "#2B2B2B"

    divider_type = st.radio(
        "نوع لایی بین و دور تا دور:",
        ["کارتن لایی (ضخامت 3 میلی‌متر)", "پلاستیک لایی (ضخامت 1 میلی‌متر)", "بدون لایی"]
    )
    divider_thick = 3.0 if "3 میلی" in divider_type else (1.0 if "1 میلی" in divider_type else 0.0)
    divider_color = "#C8A165" if divider_thick == 3.0 else "#B8E6F0"
    divider_label = "کارتن لایی (ضخامت 3mm)" if divider_thick == 3.0 else ("پلاستیک لایی (ضخامت 1mm)" if divider_thick == 1.0 else "ندارد")

    use_polybag = st.checkbox("کاور نایلونی شفاف برای هر قطعه/جفت", value=True)
    bag_margin = 2.0 if use_polybag else 0.0

with st.sidebar.expander("6. حالت محاسبه ردیف و طبقه", expanded=False):
    layout_mode = st.radio(
        "حالت محاسبه چیدمان:",
        ["بهینه‌سازی خودکار (بر اساس ابعاد)", "شبیه‌سازی دستی (ورود مستقیم ردیف و طبقه)"]
    )
    if layout_mode == "شبیه‌سازی دستی (ورود مستقیم ردیف و طبقه)":
        manual_nx = st.number_input("تعداد ردیف در کف (طول):", min_value=1, max_value=100, value=3)
        manual_ny = st.number_input("تعداد جفت/قطعه در هر ردیف (عرض):", min_value=1, max_value=100, value=7)
        manual_nz = st.number_input("تعداد طبقات در ارتفاع:", min_value=1, max_value=100, value=6)
    custom_note = st.text_area("توضیحات تکمیلی اپراتور (اختیاری):", value="", height=60)

# ================= محاسبات چیدمان =================
auto_result = calculate_optimal_packing(
    part_dims=(part_L, part_W, part_H),
    part_weight=part_weight_kg,
    container_dims=container_info["dims"],
    max_weight=container_info["max_weight"],
    divider_thick=divider_thick,
    bag_margin=bag_margin,
    parts_per_unit=parts_per_unit
)

if layout_mode == "شبیه‌سازی دستی (ورود مستقیم ردیف و طبقه)":
    vol_count = manual_nx * manual_ny * manual_nz * parts_per_unit
    weight_count = int(container_info["max_weight"] // part_weight_kg) if part_weight_kg > 0 else vol_count
    result = {
        "count": min(vol_count, weight_count),
        "nx": manual_nx, "ny": manual_ny, "nz": manual_nz,
        "p_dims": (part_L, part_W, part_H),
        "limited_by_weight": weight_count < vol_count,
        "volume_count": vol_count, "weight_count": weight_count,
        "parts_per_unit": parts_per_unit
    }
else:
    result = auto_result

# ================= تولید خودکار متن توضیحات چیدمان برای فرم =================
if result["count"] > 0:
    nx, ny, nz = result["nx"], result["ny"], result["nz"]
    middle_layers_count = max(0, nz - 1)
    outer_liner_desc = f"ابتدا کف و دور تا دور {container_info['label']} را با {divider_label} می‌پوشانیم. " if divider_thick > 0 else ""
    
    if nesting_mode == "جفت شدن (2 قطعه)":
        nesting_desc = f"سپس هر {parts_per_unit} قطعه را با هم جفت نموده (به‌طوری که سطح حساس «{sensitive_surface}» در تماس مستقیم نباشد) و "
    elif nesting_mode == "تودرتو (Nesting)":
        nesting_desc = f"سپس قطعات را به‌صورت تودرتو (Nesting) و با محافظت از سطح حساس «{sensitive_surface}» "
    else:
        nesting_desc = f"سپس قطعات را با محافظت از سطح حساس «{sensitive_surface}» "

    bag_desc = "در کاور نایلونی شفاف قرار داده و " if use_polybag else ""
    orient_desc = f"به صورت «{best_orientation}» "
    layer_desc = f"توجه شود که بین هر طبقه یک عدد {divider_label} گذاشته شود." if (divider_thick > 0 and middle_layers_count > 0) else ""
    weight_note = f" (محدودیت وزن {container_info['max_weight']} کیلوگرم اعمال شده است)." if result["limited_by_weight"] else ""
    extra_desc = f" {custom_note.strip()}" if custom_note.strip() else ""

    layout_description = (
        f"{outer_liner_desc}{nesting_desc}{bag_desc}{orient_desc}"
        f"در {nx} ردیف {ny} تایی در کف تا ارتفاع {nz} طبقه می‌چینیم. "
        f"{layer_desc}{weight_note}{extra_desc}"
    )
else:
    layout_description = "قطعه با ابعاد وارد شده در ظرف انتخابی جای نمی‌گیرد."
    middle_layers_count = 0

# آماده‌سازی سطرهای جدول اقلام مصرفی
items_rows_html = f"""
<tr>
    <td style="border:1px solid #333; padding:6px; text-align:center;">ظرف چیدمان</td>
    <td style="border:1px solid #333; padding:6px; text-align:center;">{container_info['label']}</td>
    <td style="border:1px solid #333; padding:6px; text-align:center;">1</td>
</tr>
"""
if divider_thick > 0:
    cL_cm, cW_cm = int(container_info["dims"][0]/10), int(container_info["dims"][1]/10)
    if middle_layers_count > 0:
        items_rows_html += f"""
        <tr>
            <td style="border:1px solid #333; padding:6px; text-align:center;">{divider_label}</td>
            <td style="border:1px solid #333; padding:6px; text-align:center;">لایی بین طبقات ({cL_cm}*{cW_cm} cm)</td>
            <td style="border:1px solid #333; padding:6px; text-align:center;">{middle_layers_count}</td>
        </tr>
        """
    items_rows_html += f"""
    <tr>
        <td style="border:1px solid #333; padding:6px; text-align:center;">{divider_label}</td>
        <td style="border:1px solid #333; padding:6px; text-align:center;">لایی کف و دیواره دور تا دور ظرف</td>
        <td style="border:1px solid #333; padding:6px; text-align:center;">1</td>
    </tr>
    """
if use_polybag and result["count"] > 0:
    bags_needed = int(result["count"] // parts_per_unit)
    items_rows_html += f"""
    <tr>
        <td style="border:1px solid #333; padding:6px; text-align:center;">کاور نایلونی</td>
        <td style="border:1px solid #333; padding:6px; text-align:center;">نایلون محافظ شفاف قطعه/جفت</td>
        <td style="border:1px solid #333; padding:6px; text-align:center;">{bags_needed}</td>
    </tr>
    """

img_b64 = image_to_base64(uploaded_img)
img_html = f'<img src="data:image/png;base64,{img_b64}" style="max-width:100%; max-height:240px; object-fit:contain;" />' if img_b64 else '<div style="color:#888; font-size:13px; padding:40px 10px;">تصویر قطعه آپلود نشده است</div>'
notes_html = "<br>".join([line.strip() for line in quality_notes.split("\n") if line.strip()])

form_html = f"""
<div dir="rtl" style="font-family: Tahoma, Arial, sans-serif; background:#ffffff; color:#000000; padding:12px; border:2px solid #000;">
    <table style="width:100%; border-collapse:collapse; font-size:13px;">
        <tr>
            <td style="border:1px solid #333; padding:6px; font-weight:bold; width:15%;">نام محصول :</td>
            <td style="border:1px solid #333; padding:6px; width:35%;">{product_name}</td>
            <td style="border:1px solid #333; padding:6px; font-weight:bold; width:15%;">کد قالب :</td>
            <td style="border:1px solid #333; padding:6px; width:35%;">{mold_code}</td>
        </tr>
        <tr>
            <td colspan="4" style="border:1px solid #333; padding:6px; text-align:center; font-weight:bold; background-color:#FCE4D6;">
                نکات کیفی
            </td>
        </tr>
        <tr>
            <td colspan="4" style="border:1px solid #333; padding:8px; line-height:1.8; font-size:12px;">
                {notes_html}
            </td>
        </tr>
    </table>

    <table style="width:100%; border-collapse:collapse; font-size:13px; margin-top:-1px;">
        <tr>
            <td style="width:72%; vertical-align:top; padding:0; border:1px solid #333;">
                <table style="width:100%; border-collapse:collapse;">
                    <tr style="background-color:#F2F2F2; font-weight:bold; text-align:center;">
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:6px; width:33%;">نام محصول</td>
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:6px; width:33%;">کد قطعه</td>
                        <td style="border-bottom:1px solid #333; padding:6px; width:34%;">نام قطعه</td>
                    </tr>
                    <tr style="text-align:center;">
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:8px;">{product_name}</td>
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:8px;">{part_code}</td>
                        <td style="border-bottom:1px solid #333; padding:8px;">{part_name}</td>
                    </tr>
                    <tr style="background-color:#F2F2F2; font-weight:bold; text-align:center;">
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:6px;">نام قطعات نیم‌ساخت</td>
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:6px;">کد مستربچ</td>
                        <td style="border-bottom:1px solid #333; padding:6px;">نام و کد مواد</td>
                    </tr>
                    <tr style="text-align:center;">
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:10px;">{semi_finished_name}</td>
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:10px;">{f'({masterbatch_code})' if masterbatch_code else '()'}</td>
                        <td style="border-bottom:1px solid #333; padding:10px;">{material_info}</td>
                    </tr>
                </table>

                <div style="border-bottom:1px solid #333; padding:6px 10px; font-weight:bold; background:#F9F9F9;">
                    اولویت چیدمان &nbsp;&nbsp; {priority_num}
                </div>
                <table style="width:100%; border-collapse:collapse;">
                    <tr>
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:8px; font-weight:bold; width:14%; text-align:center;">توضیحات</td>
                        <td style="border-bottom:1px solid #333; padding:8px; line-height:1.7; font-size:12.5px;">{layout_description}</td>
                    </tr>
                </table>

                <table style="width:100%; border-collapse:collapse;">
                    <tr>
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:6px; font-weight:bold; text-align:center; width:75%;">تعداد قطعات در ظرف چیدمان</td>
                        <td style="border-bottom:1px solid #333; padding:6px; font-weight:bold; text-align:center; font-size:15px;">{result['count']}</td>
                    </tr>
                </table>

                <table style="width:100%; border-collapse:collapse; font-size:12.5px;">
                    <tr style="background-color:#F2F2F2; font-weight:bold; text-align:center;">
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:5px; width:28%;">نوع</td>
                        <td style="border-bottom:1px solid #333; border-left:1px solid #333; padding:5px; width:54%;">نام</td>
                        <td style="border-bottom:1px solid #333; padding:5px; width:18%;">تعداد</td>
                    </tr>
                    {items_rows_html}
                </table>
            </td>

            <td style="width:28%; vertical-align:top; text-align:center; border:1px solid #333; padding:0;">
                <div style="background-color:#F2F2F2; border-bottom:1px solid #333; padding:6px; font-weight:bold;">تصویر قطعه</div>
                <div style="padding:10px; display:flex; align-items:center; justify-content:center; min-height:220px;">
                    {img_html}
                </div>
            </td>
        </tr>
    </table>
</div>
"""

# ================= نمایش در دو تب =================
tab1, tab2 = st.tabs(["📄 فرم توضیحات چیدمان (فرمت استاندارد)", "🧊 تصویرسازی سه‌بعدی چیدمان"])

with tab1:
    st.components.v1.html(form_html, height=600, scrolling=True)
    full_printable_html = f"<!DOCTYPE html><html lang='fa' dir='rtl'><head><meta charset='utf-8'><title>فرم چیدمان {part_name}</title></head><body style='max-width:950px; margin:20px auto;'>{form_html}</body></html>"
    st.download_button(
        label="🖨️ دانلود فرم چیدمان (قابل باز شدن در مرورگر و چاپ PDF)",
        data=full_printable_html.encode("utf-8"),
        file_name=f"Layout_{part_code}.html",
        mime="text/html"
    )

with tab2:
    if result["count"] > 0:
        fig = go.Figure()
        cL, cW, cH = container_info["dims"]
        pL, pW, pH = result["p_dims"]
        nx, ny, nz = result["nx"], result["ny"], result["nz"]
        eff_L, eff_W, eff_H = pL + bag_margin, pW + bag_margin, pH + bag_margin

        draw_container_visual(fig, container_info, divider_thick, divider_color)

        total_units_to_place = int(result["count"] // parts_per_unit)
        placed_units = 0
        max_render = 300
        rendered_count = 0

        for k in range(nz):
            z_pos = divider_thick + k * (eff_H + divider_thick)
            if divider_thick > 0 and placed_units < total_units_to_place:
                fig.add_trace(create_cuboid_mesh(
                    divider_thick, divider_thick, z_pos - divider_thick,
                    cL - 2*divider_thick, cW - 2*divider_thick, max(divider_thick, 1.5),
                    color=divider_color, name=f"لایی افقی طبقه {k+1}", opacity=0.6
                ))
            for j in range(ny):
                y_pos = divider_thick + j * (eff_W + divider_thick)
                for i in range(nx):
                    if placed_units >= total_units_to_place:
                        break
                    x_pos = divider_thick + i * (eff_L + divider_thick)
                    if rendered_count < max_render:
                        fig.add_trace(create_cuboid_mesh(
                            x_pos, y_pos, z_pos, pL, pW, pH,
                            color=part_hex_color,
                            name=f"واحد {placed_units+1} ({parts_per_unit} عدد - طبقه {k+1})",
                            opacity=0.88 if not use_polybag else 0.78
                        ))
                        rendered_count += 1
                    placed_units += 1

        fig.update_layout(
            scene=dict(
                xaxis_title='طول (mm)', yaxis_title='عرض (mm)', zaxis_title='ارتفاع (mm)',
                aspectmode='data', camera=dict(eye=dict(x=1.5, y=-1.6, z=1.1))
            ),
            margin=dict(l=0, r=0, b=0, t=20), height=600, showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.error("قطعه با این ابعاد در ظرف انتخابی جا نمی‌شود.")