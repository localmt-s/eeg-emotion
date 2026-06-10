from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / 'results' / 'figures'
OUT = ROOT / 'results' / 'figures'


def add_textbox(slide, left, top, width, height, text, size=18, bold=False, color=RGBColor(0, 0, 0), align=PP_ALIGN.CENTER):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.alignment = align
    return txBox


def create_ppt():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]

    # Slide 1: Title
    slide = prs.slides.add_slide(blank_layout)
    add_textbox(slide, Inches(1), Inches(2), Inches(11.3), Inches(1.2),
                '结合状态空间模型与频谱分析的脑电情感识别方法', size=36, bold=True)
    add_textbox(slide, Inches(1), Inches(3.5), Inches(11.3), Inches(0.6),
                'EEG Emotion Recognition via State Space Model with Spectral Curriculum Learning', size=20, color=RGBColor(100, 100, 100))
    add_textbox(slide, Inches(1), Inches(5), Inches(11.3), Inches(0.5),
                '计算机应用投稿 | 2026', size=16, color=RGBColor(128, 128, 128))

    # Slide 2: Framework overview placeholder
    slide = prs.slides.add_slide(blank_layout)
    add_textbox(slide, Inches(0.5), Inches(0.2), Inches(12), Inches(0.6),
                '图 1: 频谱课程学习 + Mamba SSM 框架', size=22, bold=True, align=PP_ALIGN.LEFT)
    add_textbox(slide, Inches(0.5), Inches(3), Inches(12), Inches(1),
                '[插入整体框架图 — 建议使用 draw.io 绘制]', size=18, color=RGBColor(150, 150, 150))
    add_textbox(slide, Inches(1), Inches(4), Inches(11), Inches(2),
                'Pipeline: 原始EEG → STFT频谱图 → 频谱课程掩码（渐进式频带揭示）→ Mamba SSM编码器 → 分类',
                size=14)

    # Slide 3: Mask coverage
    slide = prs.slides.add_slide(blank_layout)
    add_textbox(slide, Inches(0.5), Inches(0.2), Inches(12), Inches(0.6),
                '图 2: 三种 band_order 模式下的频带覆盖率', size=22, bold=True, align=PP_ALIGN.LEFT)
    img_path = str(FIGS / 'fig1_mask_coverage.png')
    if Path(img_path).exists():
        slide.shapes.add_picture(img_path, Inches(0.5), Inches(1), Inches(12), Inches(5.5))

    # Slide 4: MambaBlock
    slide = prs.slides.add_slide(blank_layout)
    add_textbox(slide, Inches(0.5), Inches(0.2), Inches(12), Inches(0.6),
                '图 3: MambaBlock 结构', size=22, bold=True, align=PP_ALIGN.LEFT)
    add_textbox(slide, Inches(0.5), Inches(2), Inches(12), Inches(4),
                '[插入 MambaBlock 结构图 — 建议使用 draw.io 绘制]\n\n'
                '输入 → Pre-LN → SSM (Selective Scan) → Conv1d → SiLU → 输出投影 → 残差连接\n'
                '包含: d_model=256, d_state=16, d_conv=4, expand=2',
                size=14)

    # Slide 5: DEAP results
    slide = prs.slides.add_slide(blank_layout)
    add_textbox(slide, Inches(0.5), Inches(0.2), Inches(12), Inches(0.6),
                '图 4: DEAP 5-fold CV 结果', size=22, bold=True, align=PP_ALIGN.LEFT)
    img_path = str(FIGS / 'fig2_deap_results.png')
    if Path(img_path).exists():
        slide.shapes.add_picture(img_path, Inches(0.5), Inches(1), Inches(8), Inches(5.5))
    add_textbox(slide, Inches(9), Inches(2), Inches(4), Inches(4),
                'DEAP (arousal 二分类)\n'
                '● Baseline: 53.17%±6.27%\n'
                '● high_to_low: 52.49%±4.15%\n'
                '● low_to_high: 50.61%±3.02%\n\n'
                '▸ 课程学习对DEAP无效\n▸ Mamba在960样本下到天花板',
                size=14, align=PP_ALIGN.LEFT)

    # Slide 6: SEED results
    slide = prs.slides.add_slide(blank_layout)
    add_textbox(slide, Inches(0.5), Inches(0.2), Inches(12), Inches(0.6),
                '图 5: SEED Session 3-fold 结果', size=22, bold=True, align=PP_ALIGN.LEFT)
    img_path = str(FIGS / 'fig3_seed_results.png')
    if Path(img_path).exists():
        slide.shapes.add_picture(img_path, Inches(0.5), Inches(1), Inches(8), Inches(5.5))
    add_textbox(slide, Inches(9), Inches(2), Inches(4), Inches(4),
                'SEED (3分类)\n'
                '● Baseline(20ep): 60.15%±6.07%\n'
                '● Equal-epoch(100ep): ~63.3%\n'
                '● high_to_low: 60.59%±3.22%\n'
                '● Buggy h2l: 63.41%±2.96%\n\n'
                '▸ 更多epoch是唯一有效因素\n▸ Buggy h2l = γ-only预热效应',
                size=14, align=PP_ALIGN.LEFT)

    # Slide 7: Ablation
    slide = prs.slides.add_slide(blank_layout)
    add_textbox(slide, Inches(0.5), Inches(0.2), Inches(12), Inches(0.6),
                '图 6: SEED 模型消融 (fold 1)', size=22, bold=True, align=PP_ALIGN.LEFT)
    img_path = str(FIGS / 'fig4_ablation.png')
    if Path(img_path).exists():
        slide.shapes.add_picture(img_path, Inches(0.5), Inches(1), Inches(8), Inches(5.5))
    add_textbox(slide, Inches(9), Inches(2), Inches(4), Inches(4),
                'SEED Fold 1 消融\n'
                '● Baseline: 56.9% (3.9M)\n'
                '● Equal-epoch: 63.6% (3.9M)\n'
                '● d=128: 61.3% (1.5M)\n'
                '● L=2: 59.6% (3.0M)\n'
                '● L=6: 52.0% (4.8M)\n\n'
                '▸ d=128性价比最高\n▸ L=6过拟合严重',
                size=14, align=PP_ALIGN.LEFT)

    # Slide 8: Conclusion
    slide = prs.slides.add_slide(blank_layout)
    add_textbox(slide, Inches(0.5), Inches(0.2), Inches(12), Inches(0.6),
                '结论', size=22, bold=True, align=PP_ALIGN.LEFT)
    add_textbox(slide, Inches(1), Inches(1.5), Inches(11), Inches(5),
                '1. Mamba SSM 在EEG频谱特征上表现优于传统模型\n\n'
                '2. 频谱课程学习修复后无显著提升：更多训练epoch是性能提升的真正原因\n\n'
                '3. DEAP arousal二分类任务接近随机：960样本下Mamba到天花板\n\n'
                '4. Session间域偏移是SEED数据集的主要挑战\n\n'
                '5. Model scaling存在最优区间：d_model=128 (1.5M) 性价比最高',
                size=16, align=PP_ALIGN.LEFT)

    out_path = OUT / 'paper_figures.pptx'
    prs.save(str(out_path))
    print(f'PPT saved to {out_path}', flush=True)


if __name__ == '__main__':
    create_ppt()
