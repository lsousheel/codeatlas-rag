"""Non-overlapping, exact full-line slices with Tree-sitter boundary hints."""
from pathlib import PurePosixPath
from tree_sitter import Language, Parser
import tree_sitter_python, tree_sitter_javascript, tree_sitter_typescript, tree_sitter_java
from .models import Chunk, digest

LANGUAGES = {
    ".py": ("python", tree_sitter_python.language),
    ".js": ("javascript", tree_sitter_javascript.language),
    ".jsx": ("javascript", tree_sitter_javascript.language),
    ".ts": ("typescript", tree_sitter_typescript.language_typescript),
    ".tsx": ("tsx", tree_sitter_typescript.language_tsx),
    ".java": ("java", tree_sitter_java.language),
}
SYMBOLS = {"function_definition", "class_definition", "function_declaration", "class_declaration",
           "method_definition", "method_declaration", "constructor_declaration", "arrow_function"}


def chunk_file(repo, revision, path, text, cfg):
    lines = text.splitlines(keepends=True)
    if not lines:
        return []
    # A single enormous line cannot preserve a full-line source slice within the budget.
    if any(len(line) > cfg.chunk_chars for line in lines):
        return []
    ext = PurePosixPath(path).suffix.lower()
    language = LANGUAGES.get(ext, (ext.lstrip(".") or "text", None))[0]
    boundaries, symbols, parsing = {0, len(lines)}, [], "fallback-lines"
    if ext in LANGUAGES:
        try:
            tree = Parser(Language(LANGUAGES[ext][1]())).parse(text.encode())
            if tree.root_node.has_error:
                raise ValueError("Parse errors")
            stack = [(tree.root_node, "")]
            while stack:
                node, parent = stack.pop()
                enclosing = parent
                if node.type in SYMBOLS:
                    name_node = node.child_by_field_name("name")
                    if name_node is None and node.parent and node.parent.type == "variable_declarator":
                        name_node = node.parent.child_by_field_name("name")
                    name = name_node.text.decode() if name_node else "anonymous"
                    enclosing = f"{parent}.{name}" if parent else name
                    start = node.start_point.row
                    end = node.end_point.row + (node.end_point.column > 0)
                    symbols.append((start, end, enclosing))
                    boundaries.update((start, end))
                stack.extend((child, enclosing) for child in reversed(node.named_children))
            parsing = "tree-sitter"
        except (ValueError, RuntimeError):
            pass
    if ext in {".md", ".mdx", ".rst"}:
        boundaries.update(i for i, line in enumerate(lines) if line.startswith("#"))
        parsing = "documentation"
    result = []
    ordered = sorted(boundaries)
    for lo, hi in zip(ordered, ordered[1:]):
        start = lo
        while start < hi:
            end, length = start, 0
            while end < hi and length + len(lines[end]) <= cfg.chunk_chars:
                length += len(lines[end])
                end += 1
            content = "".join(lines[start:end])
            enclosing = sorted((s for s in symbols if s[0] <= start < s[1]), key=lambda s: s[1] - s[0])
            symbol = enclosing[0][2] if enclosing else ""
            result.append(Chunk(digest(f"{path}:{start}:{content}"), repo, revision, path, language,
                                "documentation" if ext in {".md", ".mdx", ".rst", ".txt"} or PurePosixPath(path).name.lower() in {"readme", "license", "licence", "changelog", "contributing"} else "code",
                                symbol, start + 1, end, content, digest(content), parsing=parsing))
            start = end
    for i, chunk in enumerate(result):
        chunk.previous = result[i-1].id if i else None
        chunk.next = result[i+1].id if i+1 < len(result) else None
    return result
