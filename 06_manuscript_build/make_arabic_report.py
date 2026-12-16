"""Arabic analytic report with the internal review matrix (Markdown + Word)."""
import sys, os, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import response_content as rc

OUT = "/mnt/project-files/thesis/paper4_xai/revision_scirep_2026-12/"

# id: (ملخص التعليق, نوعه, الأولوية, القرار)
AR = {
 "E1": ("القرار: مش هيتنشر بالشكل الحالي، ولازم الرد على كل تعليقات المحكمين", "قرار تحريري", "عالية", "قبول"),
 "E2": ("العنوان لازم يبقى جملة علمية واضحة ومش سؤال", "عرض", "عالية", "قبول"),
 "E3": ("دقة النتائج، تهدئة الاستنتاجات المبالغ فيها، وشرح القيود كاملة", "منهجي", "عالية", "قبول"),
 "E4": ("الكود لازم يتودع في مستودع بيدي DOI زي Zenodo مع قسم Code Availability", "سياسة المجلة", "عالية", "قبول (محتاج إيداع منك)"),
 "R1.0": ("تمهيد: إشادة بالمنهج مع مشاكل مفاهيمية في الإطار والتفسير", "عام", "—", "—"),
 "R1.1": ("مصطلح digital twin مش مناسب لمحاكاة معايرة على بيانات تاريخية", "مفاهيمي", "عالية", "قبول"),
 "R1.2": ("لازم مؤشرات أداء مرور: تأخير، طوابير، Throughput", "منهجي (تحليل إضافي)", "عالية", "قبول"),
 "R1.3": ("تعريف equity صريح، والاعتراف إنه proxy على مستوى العربية", "مفاهيمي", "عالية", "قبول"),
 "R1.4": ("دمج المساهمات الخمسة في ثلاثة", "عرض", "متوسطة", "قبول"),
 "R1.5": ("الـ gap مش صحيح؛ فيه 3 أبحاث (Zhang 2023، Cederle 2025، MMD-TSC 2024)", "أدبيات", "عالية", "قبول"),
 "R1.6": ("مراجعة لغوية؛ جملة Fig. 2 ناقصة فعل", "لغة", "منخفضة", "قبول"),
 "R1.7": ("التغطية المكانية للدرون وطريقة بناء الشبكة", "منهجي (توضيح)", "متوسطة", "قبول"),
 "R1.8": ("إزاي اتحسبت طوابير الخروج وإيه اللي بيحصل بره الكادر", "منهجي (توضيح)", "متوسطة", "قبول"),
 "R1.9": ("وصف Max-Pressure رياضيًا بالتفصيل", "منهجي", "عالية", "قبول"),
 "R1.10": ("مبرر 3 seeds وتحليل حساسية للـ seeds", "منهجي (تحليل إضافي)", "عالية", "قبول"),
 "R1.11": ("فكرة who pays غلط مفاهيميًا: الانبعاث مش هو التعرّض (exposure)", "مفاهيمي", "عالية", "قبول جزئي"),
 "R1.12": ("الأتوبيس بيتعامل زي العربية الملاكي؛ لازم وزن الركاب", "مفاهيمي (تحليل إضافي)", "عالية", "قبول"),
 "R1.13": ("المناقشة محتاجة مقارنة بالأدبيات", "مناقشة", "متوسطة", "قبول"),
 "R1.14": ("فصل القيود الحتمية عن اختيارات التصميم", "مناقشة", "متوسطة", "قبول"),
 "R1.15": ("تبعات عملية ومعيارية للتطبيق", "مناقشة", "متوسطة", "قبول"),
 "R2.0": ("تمهيد: الموضوع مهم مع ملاحظات", "عام", "—", "—"),
 "R2.1": ("الفرق بين SAMP وAdvanced-MP محتاج مقارنة رياضية وablation", "منهجي (تحليل إضافي)", "عالية", "قبول"),
 "R2.2": ("زيادة الـ seeds وحساسية تعريف الـ baseline status", "منهجي (تحليل إضافي)", "عالية", "قبول"),
 "R2.3": ("تفاصيل PPO ومقارنة بـ RL أقوى", "منهجي (تجربة إضافية)", "عالية", "قبول (اتنفذ PressLight-style)"),
 "R2.4": ("R² للـ SGA ضعيف؛ الدقة التامة مش ضمان للموثوقية", "تفسير", "متوسطة", "قبول"),
 "R2.5": ("أخطاء الحساسات والاتصالات، و4 مراجع مقترحة", "تطبيقي", "متوسطة", "قبول التحليل ورفض المراجع بمبرر"),
 "R2.6": ("تهدئة ادعاء SAMP وتحليلات كثافة/طلب/زحام وthroughput", "منهجي (تحليل إضافي)", "عالية", "قبول"),
 "R3.0": ("تمهيد: بحث مثير للاهتمام يحتاج تعديلات بسيطة", "عام", "—", "—"),
 "R3.1": ("الأدبيات ضيقة على pressure وPPO", "أدبيات", "عالية", "قبول"),
 "R3.2": ("المنهج سليم؛ الأشكال محتاجة خط أكبر وgrayscale", "عرض", "متوسطة", "قبول"),
 "R3.3": ("بلاش we/our", "لغة", "منخفضة", "قبول"),
 "R3.4": ("الملخص مش جذاب", "عرض", "متوسطة", "قبول"),
 "R3.5": ("اختصارات مش متعرّفة في الملخص", "عرض", "متوسطة", "قبول"),
 "R3.6": ("نتائج كمية في الملخص، منها عقوبة PPO، ومقارنة بـ benchmarks", "عرض", "متوسطة", "قبول جزئي"),
 "R3.7": ("الاستشهاد المتعدد بدون شرح كل مرجع", "أدبيات", "متوسطة", "قبول"),
 "R3.8": ("إهمال البدائل الحديثة، واقتراح مراجع DAI", "أدبيات", "متوسطة", "قبول جزئي (رفض مراجع DAI بمبرر)"),
 "R3.9": ("سبب لكل مرجع في الاستشهاد المتعدد", "أدبيات", "منخفضة", "قبول"),
 "R3.10": ("آخر المقدمة: إزاي الطريقة جاية من الأحدث وبتتقارن بيه", "أدبيات", "متوسطة", "قبول"),
 "R3.11": ("المعادلات سليمة", "إشادة", "—", "—"),
 "R3.12": ("الخط صغير في Figs 2، 3، 4، 8، 10", "عرض", "متوسطة", "قبول"),
 "R3.13": ("أنماط الخطوط والاعتماد على اللون في Figs 5، 10", "عرض", "متوسطة", "قبول"),
 "R3.14": ("جداول مرافقة لـ Fig 6 وFig 8b", "عرض", "متوسطة", "قبول"),
 "R3.15": ("تعريفات قريبة للاختصارات والرموز", "عرض", "منخفضة", "قبول"),
 "R3.16": ("جدول مصطلحات في الملحق", "عرض", "منخفضة", "قبول"),
 "R3.17": ("ملاحظات للمحرر: الكتابة والأدبيات والعرض", "عام", "—", "قبول"),
}

STATUS_AR = {"Fully Addressed": "مكتمل", "Partially Addressed": "جزئي", "Requires Author Confirmation": "محتاج تأكيدك", "Requires Additional Data": "محتاج بيانات"}


def build():
    C = rc.comments()
    L = []
    A = L.append
    A("---\ntitle: \"تقرير المراجعة الداخلي – Paper 4 – Scientific Reports\"\nlang: ar\ndir: rtl\n---\n")
    A("# 1. الخلاصة\n")
    A("- القرار: Major revision. المحرر طلب الرد على كل التعليقات، وتهدئة أي استنتاج مبالغ فيه، وشرح القيود كاملة، وإيداع الكود في مستودع بيدي DOI، وعنوان مش سؤال.")
    A("- اتعمل الرد على كل التعليقات الـ45 (4 للمحرر، 16 للمحكم الأول، 7 للتاني، 18 للتالت). الحالة: 39 مكتمل، 4 جزئي، 2 محتاجين تأكيدك.")
    A("- كل التحليلات الجديدة اتعملت فعلًا واتسجلت نتايجها في فولدر `results`: عشر seeds، خمس تعريفات للـ baseline status، الطلب 0.8 و1.0 و1.2، شرائح الزحام، ablation لـ SAMP، أخطاء الحساسات، مؤشرات الأداء المروري، NOx، proxy للتعرّض، ووزن الركاب.")
    A("- النتيجة الأمينة: الـ transfer من العربيات اللي بتقف للعربيات اللي مش بتقف ثابت في كل الاختبارات لكل متحكمات الـ pressure. ميزة SAMP على Advanced-MP ثابتة (1.3 لـ 1.6 نقطة). أما ميزته على Max-Pressure فصغيرة وبتعتمد على الظروف (0.8 نقطة على عشر seeds، والحد الأعلى للفترة عند الصفر)، وده اتكتب بصراحة في الملخص والنتايج والخاتمة.")
    A("- متحكم RL أقوى (R2.3): اتنفذ PressLight-style agent (DQN بمكافأة الـ pressure) على التقاطعات المنفصلة، اتدرب 300,000 قرار على تسجيلات المعايرة الـ16، واتختار الـ checkpoint هناك (225,000)، واتجرب مرة واحدة بس على الـ39 تسجيل × 3 seeds، والبروتوكول اتسجل بالـ hash قبل التدريب. النتيجة: نفس الـ transfer (اللي بيقفوا −8.9%، اللي مش بيقفوا +7.8%، الصافي −1.1% وفترته فيها الصفر)، وSAMP أحسن منه بـ 1.9 نقطة (−3.2 لـ −0.3) على مستوى الأيام، لكن على مستوى التسجيلات الفرق مش معنوي (23 من 39، p = 0.26)، وده اتكتب زي ما هو.")
    A("- نسخة SUMO: ملفات الشبكة نفسها مكتوب فيها إنها اتعملت بـ SUMO 1.28.0 يوم 2026-10-09، فالـ runs الأساسية على 1.28.0. وأعدت الـ 117 run بتوع actuated بـ 1.28.0 فطلعوا متطابقين عربية عربية مع 1.29.0 (38,052 عربية). يعني الفرق البسيط بين الـ runs الأساسية والـ reruns مش من النسخة، ده من إعادة بناء المدخلات، والجملة اللي كانت بتلمّح إن النسخة هي السبب اتصلّحت.\n")
    A("# 2. اقتراحات العنوان (المختار هو الأول)\n")
    for t in [
        "Vehicle-level explanation shows that adaptive signal control shifts emissions from stopping to passing vehicles and guides a stop-avoiding controller (19 كلمة) – المختار: بيقول النتيجة والتصميم في جملة واحدة.",
        "Adaptive signal controllers shift emissions from stopping to passing vehicles, and a vehicle-level explanation guides a stop-avoiding controller (18 كلمة)",
        "A paired vehicle-level explanation of signal control reveals an emission transfer between vehicles and guides a stop-avoiding Max-Pressure controller (19 كلمة)",
        "Explaining signal controllers at vehicle level reveals emission transfers and yields a stop-avoiding Max-Pressure controller (15 كلمة)",
        "Signal controllers move emissions between stopping and passing vehicles, as paired simulations and explainable models show (16 كلمة)",
    ]:
        A("1. " + t)
    A("")
    A("# 3. مصفوفة المراجعة الداخلية\n")
    A("| ID | المحكم | التعليق باختصار | النوع | الأولوية | القرار | الحالة |")
    A("|:---|:-----|:--------------------------|:-------|:----|:----------|:-----|")
    for cid, (rev, num, text) in C.items():
        s, typ, pr, dec = AR[cid]
        st = STATUS_AR[rc.R[cid][4]]
        rv = {"Editor": "المحرر", "Reviewer 1": "R1", "Reviewer 2": "R2", "Reviewer 3": "R3"}.get(rev, rev)
        A("| %s | %s | %s | %s | %s | %s | %s |" % (cid, rv, s, typ, pr, dec, st))
    A("")
    A("# 4. حاجات رفضناها بأدب ومبررها\n")
    A("- مراجع الحساسات والاتصالات (R2.5): بتتكلم عن تحديد مواقع UWB وUAV–UGV وسفن ذاتية القيادة، وSAMP مش بيستخدم localization ولا شبكة اتصال. بدل ما نضيفها، اختبرنا أخطاء الحساسات فعليًا بالمحاكاة.")
    A("- مراجع DAI (R3.8): عن تتبع مسارات مركبات وطائرات وأنظمة بحرية، وبحثنا مش بيتحكم في مسار مركبة. ردّينا على الفكرة الجوهرية (اختيار زمن القرار) بتجربة 5 ثواني مقابل 10.")
    A("- MPLight وPressLight بصيغة الطريق المتصل (R2.3 وR3.6): معمولين لشبكات وطرق متصلة، والبيانات تقاطعات منفصلة، فاتنفذت نسخة PressLight-style للتقاطع المنفصل بدالهم، والباقي اتكتب كقيد.")
    A("- نموذج انتشار للتلوث (R1.11) والجسيمات PM (R1.14): مش موجودين في مخرجات المحاكاة، فاتعمل proxy واتكتب كقيد.\n")
    A("# 5. محتاجة منك (بالتحديد)\n")
    A("1. إيداع الكود على Zenodo: الحزمة جاهزة في `zenodo_package.zip`. بعد ما تنشريها حطي الـ DOI مكان `[DOI to be inserted after deposit]` في Code availability، وفي الـ README، وفي رد E4. لازم كمان تختاري الترخيص (اقتراحي MIT للكود وCC BY 4.0 للجداول).")
    A("2. النص الكامل لبحث Zhang et al. 2023 (China Automation Congress): اتوصف من عنوانه وهدفه المعلن بس، ومالوش DOI في القائمة. دورت عليه أونلاين وما لقيتش نسخة مفتوحة (بحث مؤتمر IEEE مقفول)، فمحتاجة تنزليه من IEEE Xplore بحساب الجامعة وتبعتيه أراجع الوصف.")
    A("3. إقرار الذكاء الاصطناعي: سياسة Springer Nature بتطلب توثيق استخدام الـ LLMs في الـ Methods، والإقرار الحالي بيذكر Grammarly بس. القرار ده بتاعك، وأنا ما غيرتش النص.")
    A("4. اختياري: ملفات موديلات PPO (لو عايزة تحطيها في الإيداع).")
    A("5. بعد الـ proof: بصي على الأشكال المعاد رسمها في PDF المجلة.\n")
    A("# 6. ملاحظات مهمة\n")
    A("- المراجع: 52 مرجع (38 قديم و14 جديد)، وكل مفتاح استشهاد ليه مرجع في القائمة. بيانات Goel & Kumar 2014 ما اتأكدتش أونلاين في الجلسة دي (Crossref رفض الطلب)، فالصياغة اللي بتعتمد عليه اتعمّمت. يستحسن تبصي على عنوانه في الـ PDF بتاعه.")
    A("- عدد العناصر المعروضة كبير: 14 جدول، و3 جداول ملحق، و10 أشكال. لو المحرر طلب تقليل، ممكن الملحق ينتقل للـ Supplementary Information.")
    A("- الـ Highlighted version: الإضافات والتعديلات عليها Highlight أصفر حقيقي في Word. إعادة الترقيم ما عليهاش Highlight، والمحذوف متسجل في الـ Change Log. صور الأشكال ما ينفعش يتعمل عليها Highlight، فالـ captions بس هي اللي عليها.")
    A("- أرقام الصفحات في الرد والـ Change Log محسوبة على PDF النسخة الـ highlighted، وممكن تختلف شوية في Word.")
    A("- المجلة طالبة رفع الرد كـ PDF، وهو جاهز.\n")
    A("# 7. الملفات\n")
    for f in ["Original Manuscript.docx", "Revised Manuscript – Highlighted Version.docx", "Revised Manuscript – Highlighted Version.pdf", "Revised Manuscript – Clean Version.docx",
              "Response to Reviewers – Scientific Reports.docx", "Response to Reviewers – Scientific Reports.pdf", "Detailed Manuscript Change Log.docx",
              "Final Reviewer Compliance Checklist.docx", "zenodo_package.zip", "results/ (جداول التحليلات الجديدة)"]:
        A("- " + f)
    md = OUT + "Arabic Revision Report – Paper 4.md"
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    dx = OUT + "Arabic Revision Report – Paper 4.docx"
    subprocess.run(["pandoc", md, "-o", dx, "-M", "dir=rtl", "-M", "lang=ar"], check=True)
    landscape(dx)
    return md, dx


def landscape(dx):
    """Landscape page, narrow margins, full-width matrix with set column widths, 9 pt table text."""
    from docx import Document
    from docx.shared import Cm, Pt
    from docx.enum.section import WD_ORIENT
    d = Document(dx)
    for sec in d.sections:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
        for m in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
            setattr(sec, m, Cm(1.8))
    widths = [Cm(1.4), Cm(1.6), Cm(9.6), Cm(3.4), Cm(1.8), Cm(4.0), Cm(4.2)]
    for t in d.tables:
        t.autofit = False
        if len(t.columns) == len(widths):
            for row in t.rows:
                for c, w in zip(row.cells, widths):
                    c.width = w
        for row in t.rows:
            for c in row.cells:
                for para in c.paragraphs:
                    for r in para.runs:
                        r.font.size = Pt(10)
                        rpr = r._r.get_or_add_rPr()
                        from docx.oxml.ns import qn
                        from docx.oxml import OxmlElement
                        for e in rpr.findall(qn("w:szCs")):
                            rpr.remove(e)
                        cs = OxmlElement("w:szCs"); cs.set(qn("w:val"), "20"); rpr.append(cs)
    d.save(dx)


if __name__ == "__main__":
    print(build())
