# Changelog

```python exec="on"
import pathlib
import re

text = pathlib.Path("CHANGELOG.md").read_text()
text = text.split("\n", 1)[1] if text.startswith("# ") else text   # its own title is this page's
GITHUB = "https://github.com/atomsforhumanity/linus/blob/main/"


def link(m):
    """CHANGELOG.md's links are relative to the repository root: docs/<page>.md becomes this site's
    page, any other file its copy on GitHub."""
    target = m.group(1)
    if target.startswith(("http://", "https://", "#", "mailto:")):
        return m.group(0)
    page = re.match(r"docs/([\w-]+)\.md(#.*)?$", target)
    if page:
        return f"]({page.group(1)}.md{page.group(2) or ''})"
    return f"]({GITHUB}{target})"


print(re.sub(r"\]\(([^)\s]+)\)", link, text))
```
