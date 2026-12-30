"""src 모듈의 계층을 점검한다 — 모듈은 제 계층보다 아래 계층의 모듈만 가져올 수 있다.

    python -m src.layers [--graph]

LAYERS는 아래에서 위로 적는다. 같은 계층 안에서는 목록의 앞 모듈만 가져올 수 있다 (같은 계층도 적힌 순서가 방향이다).
함수 안에서 가져오는 것도 같은 규칙으로 본다.

식자·읽기·번역·지우기는 서로 기대지 않는 나란한 갈래다 (BRANCHES). 한 줄로 적은 순서로는 위에 적힌 갈래가 아래 갈래를
가져와도 통과하므로, 다른 갈래의 모듈을 가져오는 것은 따로 막는다. 두 갈래를 함께 쓰는 모듈은 갈래 밖의 위 계층에 둔다.

밑줄로 시작하는 이름은 그 모듈 안에서만 쓴다 — 다른 src 모듈에서 가져오거나 가져온 모듈의 이름을 거쳐 읽으면 어긋남으로
찍는다 (다른 모듈이 쓰는 이름은 밑줄 없이 적는다).

어긋난 곳이 있으면 찍고 1로 끝난다. --graph를 주면 모듈마다 가져오는 src 모듈을 찍는다 (계층을 다시 짤 때 본다).
"""
import ast
import os
import sys

SRC = os.path.dirname(os.path.abspath(__file__))

LAYERS = [
    ("바탕", ["font_extensions", "font_family", "system_fonts", "page_source", "utils", "config", "progress", "data_models", "model_files",
        "kana_hangul"]),
    ("그림·글을 재는 도구", ["bubble_contours", "bubble_shape", "reading_order", "glyph_bands", "glyph_metrics",
        "text_filters", "artwork_guard", "freeform_frame", "source_rim", "ocr_spaces", "phrase_worker",
        "phrase_rules", "break_marks", "color_stats", "font_attributes", "word_readings", "apart_texts", "list_rows", "numeric_rows",
        "freeform_row_geometry", "alpha_contact"]),
    ("원고·식자·저장 공용 구조", ["page_block_geometry", "page_structure", "speech_groups"]),
    ("글자 그리기", ["text_renderer", "font_strokes"]),
    ("줄바꿈·맞춤·계획", ["text_wrapping", "fit_boundaries", "text_fitting", "layout_boundaries", "text_layout",
        "item_lines", "numeric_parts_geometry"]),
    ("검수", ["typeset_qa", "page_consistency"]),
    ("모델", ["text_mask", "size_model", "font_model", "font_analysis", "lama_ffc", "detection", "batch_manga_ocr",
        "ocr_ensemble"]),
    ("대사집·실행 상태 저장", ["serialization", "edited_pages", "replaced_pages", "checkpoint"]),
    ("책 단위 글씨체 판정", ["font_relative"]),
    ("쪽 단위 식자 규칙", ["speech_weights", "freeform_groups"]),
    ("쪽 식자 일감", ["bubble_geometry", "bubble_jobs", "freeform_jobs", "job_finalize",
        "screen_line_geometry", "page_sizes",
        "freeform_layers", "chosen_layout"]),
    ("쪽 식자", ["freeform_rows", "body_size", "bubble_position", "bubble_rows", "drawn_cap", "final_ink",
        "speech_lead", "opening_emphasis", "outside_pop", "stroke_restore", "page_drawer", "typeset_pool"]),
    ("읽기·구조화", ["furigana", "extractor"]),
    ("번역", ["translation_cli", "glossary", "term_splits", "look_cues", "translator", "break_request"]),
    ("지우기", ["erase_geometry", "inpainter"]),
    ("번역·식자 조정", ["fit_translation"]),
    ("모델·번역기 올리기", ["model_loader"]),
    ("단계", ["pass1_stage", "pass2_stage"]),
]

BRANCHES = [
    ("식자", ["쪽 단위 식자 규칙", "쪽 식자 일감", "쪽 식자"]),
    ("읽기", ["읽기·구조화"]),
    ("번역", ["번역"]),
    ("지우기", ["지우기"]),
]


def imports_of(path):
    """(파일 맨 위에서 가져오는 src 모듈들, 함수 안에서 가져오는 src 모듈들)."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    top_level = {id(node) for node in tree.body}
    top, lazy = set(), set()
    for node in ast.walk(tree):
        found = []
        if isinstance(node, ast.ImportFrom) and node.level:
            found = [node.module.split(".")[0]] if node.module else [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "src":
                found = [alias.name for alias in node.names]
            elif node.module.startswith("src."):
                found = [node.module.split(".")[1]]
        elif isinstance(node, ast.Import):
            found = [alias.name.split(".")[1] for alias in node.names if alias.name.startswith("src.")]
        (top if id(node) in top_level else lazy).update(found)
    return top, lazy


def private_imports_of(path):
    """다른 src 모듈에서 가져오거나, 가져온 src 모듈의 이름을 거쳐 읽는 밑줄 이름들 — '모듈.이름' 목록."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    found, modules = [], {}  # modules: 이 파일에서 src 모듈을 가리키는 이름 → 모듈
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module == "src" or (node.level and not node.module)):
            modules.update({alias.asname or alias.name: alias.name for alias in node.names})
        elif isinstance(node, ast.ImportFrom) and node.module and (node.level or node.module.startswith("src.")):
            module = node.module.split(".")[0 if node.level else 1]
            found += ["%s.%s" % (module, alias.name) for alias in node.names
                      if alias.name.startswith("_") and not alias.name.startswith("__")]
        elif isinstance(node, ast.Import):
            modules.update({alias.asname: alias.name.split(".")[1] for alias in node.names
                            if alias.asname and alias.name.startswith("src.")})
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules
                and node.attr.startswith("_") and not node.attr.startswith("__")):
            found.append("%s.%s" % (modules[node.value.id], node.attr))
    return sorted(set(found))


def main():
    modules = sorted(os.path.splitext(name)[0] for name in os.listdir(SRC) if name.endswith(".py") and name not in ("__init__.py", "layers.py"))
    order = {}
    for depth, (_, names) in enumerate(LAYERS):
        for at, name in enumerate(names):
            order[name] = (depth, at)
    branch_of_layer = {layer: branch for branch, layers in BRANCHES for layer in layers}
    branch = {name: branch_of_layer.get(LAYERS[depth][0]) for name, (depth, _) in order.items()}
    graph = {name: imports_of(os.path.join(SRC, name + ".py")) for name in modules}
    if "--graph" in sys.argv[1:]:
        for name in modules:
            top, lazy = graph[name]
            top, lazy = sorted(m for m in top if m in graph), sorted(m for m in lazy if m in graph and m not in top)
            print("%-18s → %s%s" % (name, ", ".join(top) or "-", ("  | 함수 안: " + ", ".join(lazy)) if lazy else ""))
    unplaced = [name for name in modules if name not in order]
    gone = [name for name in order if name not in graph]
    wrong = []
    for name in modules:
        if name not in order:
            continue
        top, lazy = graph[name]
        for target in sorted((top | lazy) & set(graph)):
            if target == name or target not in order:
                continue
            if order[target] >= order[name]:
                same = order[target][0] == order[name][0]
                wrong.append("%s(%s) → %s(%s)%s%s" % (name, LAYERS[order[name][0]][0], target, LAYERS[order[target][0]][0],
                                                     " — 같은 계층의 뒤 모듈" if same else " — 위 계층",
                                                     " · 함수 안" if target not in top else ""))
            elif branch[name] and branch[target] and branch[name] != branch[target]:
                wrong.append("%s(%s 갈래) → %s(%s 갈래) — 다른 갈래%s" % (name, branch[name], target, branch[target],
                                                                 " · 함수 안" if target not in top else ""))
        for private in private_imports_of(os.path.join(SRC, name + ".py")):
            if not private.startswith(name + "."):
                wrong.append("%s → %s — 밑줄 이름을 다른 모듈에서 씀" % (name, private))
    if unplaced:
        print("계층에 적히지 않은 모듈:", ", ".join(unplaced))
    if gone:
        print("계층에 적혔지만 없는 모듈:", ", ".join(gone))
    for line in wrong:
        print("어긋남:", line)
    print("모듈 %d개 · 어긋난 가져오기 %d곳" % (len(modules), len(wrong)))
    return 1 if (wrong or unplaced or gone) else 0


if __name__ == "__main__":
    sys.exit(main())
