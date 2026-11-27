"""Build a clean, academic group-meeting PPTX matching the user's own minimalist NWNU style."""
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

TEMPLATE = Path(r"C:\Users\刘畅\.gemini\antigravity\brain\5f3eef98-8d82-437b-a7c6-d05f7c81332a\.user_uploaded\media_1795673428122_2a649f9a.pptx")
REPORT_DIR = Path(r"e:\DeskTop\毫米波三维重建复现\汇报材料")
OUT_PPTX = REPORT_DIR / "毫米波三维重建阶段汇报_初稿_2026-11-26.pptx"

# Restrained academic palette (matching user's own PPT)
NAVY = RGBColor(0x1B, 0x49, 0x80)
TEXT_MAIN = RGBColor(0x22, 0x22, 0x22)
TEXT_SUB = RGBColor(0x55, 0x55, 0x55)
TBL_HDR_BG = RGBColor(0xE8, 0xF0, 0xF8)
TBL_ALT_BG = RGBColor(0xF8, 0xFA, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE_GRAY = RGBColor(0xC8, 0xD2, 0xDC)
ACCENT_BLUE = RGBColor(0x2B, 0x5B, 0x84)
SOFT_BOX = RGBColor(0xF7, 0xF9, 0xFC)

FONT_CN = "微软雅黑"


def clear_slide_shapes(slide):
    spTree = slide.shapes._spTree
    for sh in list(slide.shapes):
        spTree.remove(sh._element)


def move_slide(prs, old_idx: int, new_idx: int):
    xml_slides = prs.slides._sldIdLst
    el = xml_slides[old_idx]
    xml_slides.remove(el)
    xml_slides.insert(new_idx, el)


def add_top_right_squares(slide):
    specs = [
        (9.49, 0.00, 0.51, 0.51, RGBColor(0x5B, 0x9B, 0xD5)),
        (9.26, 0.00, 0.23, 0.23, RGBColor(0xD6, 0xE6, 0xF5)),
        (9.77, 0.51, 0.23, 0.23, RGBColor(0xD6, 0xE6, 0xF5)),
    ]
    for x, y, w, h, col in specs:
        sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = col
        sh.line.fill.background()


def add_title(slide, text: str):
    """Single clean title matching user's PPT header style (no AI subtitle badges)."""
    add_top_right_squares(slide)
    tb = slide.shapes.add_textbox(Inches(1.38), Inches(0.35), Inches(7.70), Inches(0.50))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = text
    r.font.name = FONT_CN
    r.font.size = Pt(20)
    r.font.bold = True
    r.font.color.rgb = TEXT_MAIN


def add_picture_fit(slide, img_path: Path, box_x, box_y, box_w, box_h):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if box_w / box_h > ratio:
        h = box_h
        w = h * ratio
    else:
        w = box_w
        h = w / ratio
    x = box_x + (box_w - w) / 2.0
    y = box_y + (box_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    return x, y, w, h


def set_cell_borders(cell, color="CBD5E1", sz="6", top=True, bottom=True, left=False, right=False):
    tcPr = cell._tc.get_or_add_tcPr()
    for side, enabled in (("lnT", top), ("lnB", bottom), ("lnL", left), ("lnR", right)):
        existing = tcPr.find(f"{{http://schemas.openxmlformats.org/drawingml/2006/main}}{side}")
        if existing is not None:
            tcPr.remove(existing)
        if enabled:
            ln = parse_xml(
                f'<a:{side} {nsdecls("a")} w="{int(sz)*1270}" cap="flat" cmpd="sng" algn="ctr">'
                f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill></a:{side}>'
            )
        else:
            ln = parse_xml(f'<a:{side} {nsdecls("a")}><a:noFill/></a:{side}>')
        tcPr.append(ln)


def add_academic_table(slide, x, y, w, h, headers, rows, col_widths=None, font_size=9.8, header_size=10.2):
    """Clean horizontal-line academic table (matching user's own PPT tables)."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    tbl.first_row = False
    tbl.horz_banding = False
    if col_widths:
        for idx, cw in enumerate(col_widths):
            tbl.columns[idx].width = Inches(cw)

    # Header row
    for c, htext in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = TBL_HDR_BG
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.05)
        cell.margin_bottom = Inches(0.05)
        set_cell_borders(cell, color="1B4980", sz="10", top=True, bottom=True, left=False, right=False)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = htext
        r.font.name = FONT_CN
        r.font.size = Pt(header_size)
        r.font.bold = True
        r.font.color.rgb = NAVY

    # Data rows
    for r_idx, row in enumerate(rows):
        is_last = (r_idx == len(rows) - 1)
        bg = TBL_ALT_BG if (r_idx % 2 == 1) else WHITE
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.04)
            cell.margin_bottom = Inches(0.04)
            set_cell_borders(
                cell,
                color="1B4980" if is_last else "CBD5E1",
                sz="10" if is_last else "5",
                top=False, bottom=True, left=False, right=False,
            )
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.line_spacing = 1.12
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_CN
            r.font.size = Pt(font_size)
            r.font.bold = (c_idx == 0)
            r.font.color.rgb = NAVY if c_idx == 0 else TEXT_MAIN
    return tbl_shape


def add_section_box(slide, x, y, w, h, heading, items, font_size=10.0, heading_size=11.0, fill=None):
    """Minimalist plain box (white or very faint tint, thin border, no colored sidebars or shadows)."""
    if fill is not None:
        sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
        sh.line.color.rgb = LINE_GRAY
        sh.line.width = Pt(0.75)
        sh.shadow.inherit = False

    tb = slide.shapes.add_textbox(Inches(x + 0.10), Inches(y + 0.06), Inches(w - 0.18), Inches(h - 0.12))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    first = True
    if heading:
        p = tf.paragraphs[0]
        p.space_after = Pt(4)
        r = p.add_run()
        r.text = heading
        r.font.name = FONT_CN
        r.font.size = Pt(heading_size)
        r.font.bold = True
        r.font.color.rgb = NAVY
        first = False
    for item in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(3.5)
        p.line_spacing = 1.16
        if isinstance(item, tuple):
            r1 = p.add_run()
            r1.text = item[0]
            r1.font.name = FONT_CN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = TEXT_MAIN
            r2 = p.add_run()
            r2.text = item[1]
            r2.font.name = FONT_CN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = TEXT_MAIN
        else:
            r = p.add_run()
            r.text = item
            r.font.name = FONT_CN
            r.font.size = Pt(font_size)
            r.font.color.rgb = TEXT_MAIN


def add_note_line(slide, x, y, w, text, size=9.5, bold_prefix=""):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.40))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.line_spacing = 1.15
    if bold_prefix:
        r0 = p.add_run()
        r0.text = bold_prefix
        r0.font.name = FONT_CN
        r0.font.size = Pt(size)
        r0.font.bold = True
        r0.font.color.rgb = NAVY
    r = p.add_run()
    r.text = text
    r.font.name = FONT_CN
    r.font.size = Pt(size)
    r.font.color.rgb = TEXT_SUB


def build_deck():
    prs = Presentation(str(TEMPLATE))
    clear_slide_shapes(prs.slides[1])
    clear_slide_shapes(prs.slides[2])
    content_layout = prs.slide_layouts[2]  # 1_标题和内容

    # ------------------------------------------------------------------
    # P1: 封面（完全贴合用户上次组会 PPT 的极简居中风格）
    # ------------------------------------------------------------------
    s1 = prs.slides[0]
    tb = s1.shapes.add_textbox(Inches(0.90), Inches(1.85), Inches(8.20), Inches(1.20))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    p.space_after = Pt(14)
    r = p.add_run()
    r.text = "毫米波三维重建复现与后续研究计划"
    r.font.name = FONT_CN
    r.font.size = Pt(30)
    r.font.bold = True
    r.font.color.rgb = NAVY

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = "汇报人：刘畅"
    r2.font.name = FONT_CN
    r2.font.size = Pt(16)
    r2.font.color.rgb = TEXT_SUB

    # ------------------------------------------------------------------
    # P2: 汇报内容（复用用户同款 4 列目录表）
    # ------------------------------------------------------------------
    s2 = prs.slides[1]
    add_title(s2, "汇报内容")
    add_academic_table(
        s2, 0.55, 1.28, 8.90, 3.20,
        headers=["顺序", "模块", "涉及工作 / 资料", "主要内容"],
        rows=[
            ["01", "复现总览与数据说明", "mmNorm · GeRaF 1.0 · GeRaF 2.0", "三篇论文复现指标汇总、数据来源及与原论文的边界说明"],
            ["02", "逐篇复现与问题排查", "MITO 实测数据 + 12 视角合成数据", "每篇复现效果、遇到的问题、定位的原因及对应修改"],
            ["03", "复现中衍生的想法", "结合 WiP (MobiCom '26) 思路", "针对复现中暴露出来的 4 个具体问题提出改进思路"],
            ["04", "材料测地线与后续计划", "35 篇材料感知文献 + 实验室现有设备", "领域演化与失效点梳理、硬件分工与下一阶段实验安排"],
        ],
        col_widths=[0.65, 1.95, 2.55, 3.75],
        font_size=10.5, header_size=11.0,
    )

    # ------------------------------------------------------------------
    # P3: 复现总览与数据口径说明
    # ------------------------------------------------------------------
    s3 = prs.slides[2]
    add_title(s3, "复现总览与数据来源说明")
    add_picture_fit(s3, REPORT_DIR / "00_三篇论文复现量化总览.png", 0.45, 0.99, 9.10, 2.36)
    add_academic_table(
        s3, 0.45, 3.40, 9.10, 1.32,
        headers=["论文", "使用数据", "严格按原论文执行的部分", "我们补充或修改的部分"],
        rows=[
            ["mmNorm (MobiSys '25)", "MITO 实测 NLOS（3 物体）", "官方完整 4 步重建代码与 15 mm F-score 口径", "补建真值配准与 SAR/频率干涉基线；修正勺子倒扣真值姿态"],
            ["GeRaF 1.0 (NeurIPS '25)", "MITO 实测糖盒 LOS（8,192 chirps）", "官方 CUDA 匹配滤波/射线追踪算子与 NeuS 骨架", "单面孔径数据适配；修复 inv_s 退化与采样失相干，去掉 sdf_offset"],
            ["GeRaF 2.0 (CVPR '26)", "12 视角奈奎斯特合成球壳", "官方物理正演引擎、ULoS 薄壳语义与 Eq.14 思路", "修复官方 L1132 dists/z_vals Bug；改用薄壳解耦 SDF + 空壳对照"],
        ],
        col_widths=[1.70, 2.05, 2.55, 2.80],
        font_size=8.4, header_size=8.8,
    )

    # ------------------------------------------------------------------
    # P4: [1] mmNorm：实测复现结果与勺子真值修正
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(content_layout)
    add_title(s4, "[1] mmNorm：实测 NLOS 复现结果")
    add_picture_fit(s4, REPORT_DIR / "01_mmNorm_三方法NLOS总览对比.png", 0.45, 1.06, 4.10, 3.70)

    add_academic_table(
        s4, 4.75, 1.12, 4.80, 1.72,
        headers=["NLOS 物体", "mmNorm F15", "中位误差", "SAR(50%)", "频率干涉"],
        rows=[
            ["Sugar Box", "99.8%", "1.56 mm", "82.1%", "85.4%"],
            ["Spoon（修正）", "95.7%", "3.58 mm", "46.4%", "43.7%"],
            ["Mug", "95.0%", "1.35 mm", "68.2%", "62.4%"],
        ],
        col_widths=[1.25, 1.00, 0.85, 0.85, 0.85],
        font_size=9.5, header_size=9.8,
    )

    add_section_box(
        s4, 4.75, 3.00, 4.80, 1.72,
        heading="复现中排查并解决的问题",
        items=[
            ("问题：", "最初评估 Spoon 时，F15 偏低（92.7%），中位误差 8.35 mm，且侧视图里参考网格与雷达重建弯曲方向相反。"),
            ("排查与解决：", "核查 evaluate_spoon.py 发现自动配准选成了倒扣的 YCB 参考姿态。强制对齐物理凹面朝上姿态并重跑后，中位误差降到 3.58 mm，F15 升至 95.7%，同时同步重绘了全部基线图。"),
        ],
        font_size=9.6, heading_size=10.8, fill=SOFT_BOX,
    )

    # ------------------------------------------------------------------
    # P5: [1] mmNorm：复现中观察到的局限
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(content_layout)
    add_title(s5, "[1] mmNorm：复现中观察到的局限")
    add_picture_fit(s5, REPORT_DIR / "04_mmNorm_马克杯NLOS对比_含杯柄假岛暴露.png", 0.45, 1.15, 5.10, 3.30)

    add_section_box(
        s5, 5.70, 1.15, 3.85, 1.65,
        heading="局限 1：单法向假设在凹面/近邻处失效",
        items=[
            "• 现象（左图 Mug）：俯视杯柄空心环内多出一小块孤立假点；侧视图中杯柄被压成水平薄片（z ≈ -395 mm）。",
            "• 原因：surface_normal_est.cu 对每个体素只估计一个主导法向，相邻不同朝向表面回波叠加时会发生法向干涉（这也是 WiP 2026 要解决的问题）。",
        ],
        font_size=9.4, heading_size=10.5, fill=SOFT_BOX,
    )
    add_section_box(
        s5, 5.70, 2.95, 3.85, 1.60,
        heading="局限 2：后段离散等值面搜索耗时高",
        items=[
            "• 现象：2 个连通组件的马克杯运行耗时约 117 分钟。",
            "• 原因：isosurface_optimization.py 用手写 O(N²) 矩阵乘代替 FFT，且多组件偏移采用 O(I^N) 笛卡尔组合枚举，组件数增多后难以扩展。",
        ],
        font_size=9.4, heading_size=10.5, fill=SOFT_BOX,
    )

    # ------------------------------------------------------------------
    # P6: [2] GeRaF 1.0：实测深度漂移排查与修复
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(content_layout)
    add_title(s6, "[2] GeRaF 1.0：深度漂移排查与修复")
    add_picture_fit(s6, REPORT_DIR / "06_GeRaF1_糖盒实测因果修复对比.png", 0.45, 1.10, 5.00, 3.55)

    add_section_box(
        s6, 5.60, 1.10, 3.95, 1.98,
        heading="问题 -> 排查 -> 修改",
        items=[
            ("问题：", "在实测 MITO 糖盒 LOS（8,192 chirps）上，直接取 SDF=0 整体下沉 -20~-30 mm（中列），F15 只有 14.3%。"),
            ("排查：", "① 核实 CUDA 算子已含 0.15 m 路径偏置（排除缺偏置）；② 无 Eikonal 且 inv_s 退化到 11.8，导致回波面比 SDF=0 靠前约 20 mm；③ bank_size=8 跨步随机缓存失相干，压制训练信号；④ 空间反射率 MLP 在背景处压低反射率而非雕刻 SDF。"),
            ("修改：", "加 Eikonal(0.1) + 冻结 inv_s=148.4 + 改 bank_size=2 + 改回官方标量功率头，不加任何人工偏移。"),
        ],
        font_size=8.9, heading_size=10.5, fill=SOFT_BOX,
    )

    add_academic_table(
        s6, 5.60, 3.20, 3.95, 1.48,
        headers=["方法（直接 SDF=0）", "F15", "F10", "双向误差", "Δz"],
        rows=[
            ["修复前 (8k chirps)", "14.3%", "0.0%", "20.8 mm", "-19.8 mm"],
            ["全孔径 MF+Poisson", "45.6%", "26.8%", "16.0 mm", "-8.6 mm"],
            ["修复后 (8k chirps)", "90.7%", "78.2%", "7.0 mm", "-4.2 mm"],
        ],
        col_widths=[1.35, 0.56, 0.56, 0.70, 0.78],
        font_size=8.4, header_size=8.6,
    )

    # ------------------------------------------------------------------
    # P7: [3] GeRaF 2.0：遮挡球壳问题排查与薄壳解耦
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(content_layout)
    add_title(s7, "[3] GeRaF 2.0：遮挡球壳排查与薄壳解耦")
    add_picture_fit(s7, REPORT_DIR / "07_GeRaF2_薄壳解耦内球与空壳负对照.png", 0.45, 1.04, 9.10, 2.25)

    add_academic_table(
        s7, 0.45, 3.38, 9.10, 1.44,
        headers=["维度", "前序 45/45 失败原因（问题排查）", "修改后的薄壳解耦做法与验证结果"],
        rows=[
            ["采样与拓扑", "8×8 阵列间距 11.4 mm (≈3λ) 导致栅瓣比内球亮；旧 Oracle 用 max(out,-in) 违背原文 Fig.2b 薄壳语义", "加密至 24×24 奈奎斯特采样（背景噪声降 17 倍）；按 Fig.2b 由视觉外壳构造薄壁 f_shell = |f_v + t/2| - t/2"],
            ["网络与代码", "单 SDF 实心初始化后内部透射率 T→0；官方 rf_rendering.py L1132 将深度 z_vals 误写为步长 dists", "先修复 L1132 Bug 跑公平单 SDF 基线（仍为 0 内球）；改用薄壳 + 独立内层 SDF + 外壳/内物双标量功率"],
            ["定量结果", "标准单 SDF：12 视角 MF 相关 0.387，独立内球 0 个；去掉外壳深度锁虽能抓内球但丢失外壳", "偏心内球（零内球 GT 监督）：F5=93.8%，双向误差 2.44 mm，质心误差 1.26 mm；空壳对照为 0 个内球（无伪影）"],
        ],
        col_widths=[1.15, 3.85, 4.10],
        font_size=8.5, header_size=9.0,
    )

    # ------------------------------------------------------------------
    # P8: 复现过程中衍生的想法（Ideas）
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(content_layout)
    add_title(s8, "复现过程中衍生的研究想法")
    add_academic_table(
        s8, 0.45, 1.12, 9.10, 3.12,
        headers=["想法", "复现中遇到的具体问题", "初步改进思路", "当前状态"],
        rows=[
            ["想法 A\n多峰法向约束 SDF", "mmNorm 杯柄单法向干涉出假岛；GeRaF 1.0 糖盒四角偏圆润；WiP 后段聚类拼装易跳变", "不做聚类，直接用 WiP 方向加权多峰法向谱 P(v,n) 对神经 SDF 近零等值面梯度做软约束", "待在 MITO 马克杯上验证"],
            ["想法 B\n等值面搜索加速", "mmNorm 2 组件马克杯耗时 117 分钟（手写 O(N²) DFT + O(I^N) 组合枚举）", "利用雷达回波线性叠加性，按 O(N·I) 预计算各组件频域响应并用 torch.fft.fft 加速", "代码瓶颈已定位"],
            ["想法 C\n无偏零等值面锚定", "4 cm 带宽主瓣下 inv_s 退化，导致 SDF=0 滞后回波面 20–30 mm（官方靠 sdf_offset 补偿）", "冻结高锐度 inv_s + 强 Eikonal + 同帧高相干采样，锁死回波面与零等值面", "已在 MITO 糖盒实测验证"],
            ["想法 D\n薄壳解耦 ULoS", "GeRaF 2.0 单 SDF 从实心视觉外壳出发，内部透射率趋近 0，无法分离隐藏内物", "视觉锚定薄壳 + 独立内层 SDF + 双标量功率；后续可扩展为同时估计壳厚与衰减", "已在 12 视角合成场景验证"],
        ],
        col_widths=[1.35, 2.75, 3.45, 1.55],
        font_size=9.2, header_size=9.8,
    )
    add_note_line(
        s8, 0.45, 4.36, 9.10,
        "将想法 A、C、D 结合起来，用 WiP 的多峰法向谱补齐 GeRaF 缺乏显式法向约束的短板，同时用薄壳解耦和无偏零等值面保证透视场景下的连续重建。",
        size=9.8, bold_prefix="整合思路：",
    )

    # ------------------------------------------------------------------
    # P9: 毫米波材料感知：测地线地图梳理
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(content_layout)
    add_title(s9, "毫米波材料感知：测地线地图梳理（35 篇文献）")
    add_note_line(
        s9, 0.45, 1.06, 9.10,
        "材料的本征介电/含水信号变化（dB 或亚 dB 级）远小于距离、角度、形状、容器等几何与环境变化，商用雷达观测维度不足以直接分开两者。",
        size=9.6, bold_prefix="领域主要矛盾：",
    )

    add_academic_table(
        s9, 0.45, 1.50, 9.10, 2.06,
        headers=["演化阶段", "代表工作", "核心思路", "留下的问题"],
        rows=[
            ["S0 控制场景拟合", "FG-LiquID · Glucose · mmSoMo", "用夹具/固定距离把几何冻结，再分类或拟合", "离开固定摆放或换容器即失效"],
            ["S1 差分/比值消混杂", "Chen22 · LiqRay+ · CRFusion", "找对目标不敏感的参考量相减或相除", "依赖空场静止、埋深已知或正对入射假设"],
            ["S2 增加观测维度", "RFVibe · HydraNet · SurfRadar", "引入声激励、多角度、双极化或二维扫描成像", "观测代价高（大孔径、机械扫描耗时久）"],
            ["S3 外部锚点剥离几何", "GeRaF 2.0 · GaMi · VLMaterial", "借视觉或声学先定几何/尺度，雷达专注反演物性", "锚点模态自身会失效；且普遍假设单一表面"],
        ],
        col_widths=[1.55, 2.15, 2.85, 2.55],
        font_size=8.8, header_size=9.2,
    )

    add_section_box(
        s9, 0.45, 3.66, 9.10, 1.12,
        heading="两个关键失效点及与本项目的交汇",
        items=[
            ("失效点 1（观测代价）：", "现有几何-材料解耦依赖大孔径或长耗时扫描 -> 测地线课题 A 提出用 RGB-D 提供真实距离、法向和面积，替代大孔径与 VLMaterial 的 PRCA 经验近似。"),
            ("失效点 2（分层介质）：", "容器+液体、中空盒、果皮+果肉均是多层介质，单界面假设只能测出失真的表观介电常数 -> 与我们在 GeRaF 2.0 验证的“薄壳 + 内物”分层解耦思路一致（课题 B）。"),
        ],
        font_size=9.0, heading_size=10.0, fill=SOFT_BOX,
    )

    # ------------------------------------------------------------------
    # P10: 现有实验室硬件条件评估
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(content_layout)
    add_title(s10, "现有实验室硬件条件与实验分工")
    add_academic_table(
        s10, 0.45, 1.12, 9.10, 2.82,
        headers=["设备类型", "现有型号 / 体制", "在实验中的分工", "使用注意点"],
        rows=[
            ["毫米波雷达", "TI 77 GHz 雷达 + DCA1000 采集卡", "采集原始复数 IQ 拍频信号，直接适配 mmNorm / WiP / GeRaF 底层算子", "用金属角反射器一次性标定固有距离偏置 d0"],
            ["扫描机构", "XY 轴 SAR 成像导轨", "高精度平面二维扫描，步长设为 ≤ 2 mm (≈ λ/2) 满足奈奎斯特采样", "初期采用步进停拍减少抖动；不硬做 360° 球面扫描"],
            ["主力深度相机", "奥比中光 Gemini 335L / 336L（主动双目）", "0.2–0.6 m 近距拍摄无遮挡真值与纸盒外壳，无 ToF 多路径畸变", "336L 带滤光片，室内反光环境下更稳定"],
            ["补充深度相机", "Femto Bolt (iToF) / Gemini 305g (微距)", "Femto Bolt 拍 0.5–1.5 m 平整大外壳；305g 拍 2 cm 凹痕局部真值", "金属反光件先扫雷达，保持不动再喷哑光剂拍真值"],
        ],
        col_widths=[1.20, 2.25, 3.15, 2.50],
        font_size=9.0, header_size=9.5,
    )

    add_section_box(
        s10, 0.45, 4.06, 9.10, 0.72,
        heading=None,
        items=[
            ("采数配准思路（物体保持不动）：", "① 开盒拍 RGB-D（作为 3D 真值 GT） -> ② 直接扣上纸盒，拍遮挡 RGB-D（作为外壳几何 f_v）+ XY 导轨扫 TI 雷达原始数据。一次标定相机-雷达外参后，即可获得严格对齐的实测盒内数据。"),
        ],
        font_size=9.3, fill=SOFT_BOX,
    )

    # ------------------------------------------------------------------
    # P11: 后续计划与初步设想
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(content_layout)
    add_title(s11, "后续计划与初步设想")

    add_section_box(
        s11, 0.45, 1.08, 4.45, 1.56,
        heading="初步设想 1（近期：单面透视 3D 重建）",
        items=[
            "• 聚焦 XY 导轨天然适配的“俯视单面平面孔径”场景（与 mmNorm / WiP 一致）。",
            "• 在无偏薄壳解耦神经 SDF 中引入 WiP 多峰法向谱软约束，解决杯柄假岛、凹面塌陷和盒内复杂物体重建问题。",
        ],
        font_size=9.3, heading_size=10.5, fill=SOFT_BOX,
    )
    add_section_box(
        s11, 5.10, 1.08, 4.45, 1.56,
        heading="初步设想 2（中期：结合材料测地线课题 A/B）",
        items=[
            "• 用奥比中光 RGB-D 提供真实距离、法向与照射面积，替代 VLMaterial 中的 PRCA 近似。",
            "• 结合薄壳分层正演模型剥离外盒或容器壁影响，尝试在同一平台上同时估计物体几何与本征介电常数 ε。",
        ],
        font_size=9.3, heading_size=10.5, fill=SOFT_BOX,
    )

    add_academic_table(
        s11, 0.45, 2.80, 9.10, 1.98,
        headers=["阶段", "时间安排", "具体工作内容", "预期产出"],
        rows=[
            ["阶段 1", "第 1–2 周", "在现有 MITO 马克杯与勺子实测数据上，实现多峰法向谱软监督 + 无偏神经 SDF", "对比纯 mmNorm 与纯 GeRaF 的消融实验结果"],
            ["阶段 2", "第 3 周", "打通 pyorbbecsdk + DCA1000 + XY 导轨采集脚本；完成雷达距离偏置与相机外参标定", "可稳定复用的自有硬件采集与配准流程"],
            ["阶段 3", "第 4–6 周", "采集 4 类实测场景：规则件、杯柄/2cm 凹痕难例、纸盒内隐藏物体、空纸盒负对照", "完成实测数据验证并整理对比分析"],
        ],
        col_widths=[0.85, 1.05, 4.50, 2.70],
        font_size=9.1, header_size=9.5,
    )

    # ------------------------------------------------------------------
    # P12: 谢谢（保留原模板尾页）
    # ------------------------------------------------------------------
    move_slide(prs, 3, len(prs.slides) - 1)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved clean academic {len(prs.slides)}-slide PPTX to: {OUT_PPTX}")


if __name__ == "__main__":
    build_deck()
