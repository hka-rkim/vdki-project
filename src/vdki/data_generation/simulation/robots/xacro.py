"""Expand ROS xacro macros into a URDF element tree."""

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

QUOTE_PAIR_LENGTH = 2

SKIPPED_TAGS = {"ros2_control", "gazebo", "transmission"}
type Scope = dict[str, object]
type Blocks = dict[str, ET.Element]
type Parameter = tuple[str, str | None, bool, bool]


class _YamlDict(dict[str, object]):
    """xacro allows attribute access into loaded YAML (`cfg.kinematics.shoulder`)."""

    def __getattr__(self, key: str) -> object:
        try:
            return _wrap(self[key])
        except KeyError as e:
            raise AttributeError(key) from e

    def __getitem__(self, key: str) -> object:
        return _wrap(dict.__getitem__(self, key))


def _wrap(v: object) -> object:
    return _YamlDict(v) if isinstance(v, dict) and not isinstance(v, _YamlDict) else v


class _YamlLoader(yaml.SafeLoader):
    """xacro's YAML tags for angles (used e.g. in the UR joint limit files)."""


def _angle(loader: _YamlLoader, node: yaml.Node) -> float:
    if not isinstance(node, yaml.ScalarNode):
        raise ValueError("Expected a scalar angle")
    value = float(loader.construct_scalar(node))
    return math.radians(value) if node.tag == "!degrees" else value


_YamlLoader.add_constructor("!degrees", _angle)
_YamlLoader.add_constructor("!radians", _angle)


class _XacroModule:
    @staticmethod
    def load_yaml(path: str) -> object:
        return _wrap(yaml.load(Path(path).read_text(), Loader=_YamlLoader))


_EVAL_GLOBALS = {
    "__builtins__": {},
    **{k: getattr(math, k) for k in dir(math) if not k.startswith("_")},
    "radians": math.radians,
    "degrees": math.degrees,
    "abs": abs,
    "min": min,
    "max": max,
    "float": float,
    "int": int,
    "str": str,
    "len": len,
    "bool": bool,
    "round": round,
    "True": True,
    "False": False,
    "true": True,
    "false": False,
    "xacro": _XacroModule,
    "load_yaml": _XacroModule.load_yaml,
}


def _is_xacro(tag: str) -> bool:
    return tag.startswith("{") and tag[1 : tag.index("}")].rstrip("/#").endswith("xacro")


def _local(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _number(text: object) -> object:
    """xacro treats numeric property/argument text as numbers inside ${...}."""
    if not isinstance(text, str):
        return text
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def _truth(value: object) -> bool:
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1"):
            return True
        if v in ("false", "0", ""):
            return False
        raise ValueError(f"not a boolean: {value!r}")
    return bool(value)


class Xacro:
    """Minimal xacro expander, enough for the maker / ROS-Industrial description packages."""

    def __init__(self, packages: dict[str, Path], args: dict[str, str] | None = None) -> None:
        self.packages = packages
        self.args = dict(args or {})
        self.macros: dict[str, tuple[list[Parameter], ET.Element]] = {}

    def expand(self, path: Path) -> ET.Element:
        root = ET.parse(path).getroot()
        out = ET.Element(_local(root.tag), dict(root.attrib))
        self.root: Scope = {}
        out.extend(self._children(root, self.root, {}))
        return out

    def _dollar(self, text: str, scope: Scope) -> str:
        def sub(m: re.Match[str]) -> str:
            inner = re.sub(r"\$\{(.*?)\}", lambda e: _fmt(eval(e.group(1), _EVAL_GLOBALS, scope)), m.group(1))
            cmd, _, arg = inner.strip().partition(" ")
            if cmd == "find":
                return str(self.packages[arg.strip()])
            if cmd == "arg":
                return str(self.args[arg.strip()])
            raise ValueError(f"unsupported substitution $({m.group(1)})")

        return re.sub(r"\$\(((?:[^()$]|\$\{[^}]*\})+)\)", sub, text)

    def _subst(self, text: str, scope: Scope) -> object:
        text = self._dollar(text, scope)
        full = re.fullmatch(r"\$\{(.*)\}", text.strip(), flags=re.S)
        if full and "${" not in full.group(1):
            return eval(full.group(1), _EVAL_GLOBALS, scope)
        return re.sub(r"\$\{(.*?)\}", lambda m: _fmt(eval(m.group(1), _EVAL_GLOBALS, scope)), text)

    def _str(self, text: str, scope: Scope) -> str:
        return _fmt(self._subst(text, scope))

    def _parse_params(self, spec: str) -> list[Parameter]:
        params: list[Parameter] = []
        default: str | None
        for p in spec.split():
            block = p.startswith("*")
            name, sep, default = p.lstrip("*").partition(":=")
            if not sep:
                name, sep, default = name.partition("=")
            inherit = bool(sep) and default.startswith(
                "^"
            )  # "^" / "^|default": take the caller's variable of that name
            default = (
                (default.removeprefix("^|") if default != "^" else None) if inherit else (default if sep else None)
            )
            if (
                default is not None
                and len(default) >= QUOTE_PAIR_LENGTH
                and default[0] == default[-1]
                and default[0] in "'\""
            ):
                default = default[1:-1]
            params.append((name, default, block, inherit))
        return params

    def _property(self, child: ET.Element, scope: Scope, blocks: Blocks) -> None:
        parent = scope.get("__parent__", scope)
        if not isinstance(parent, dict):
            raise ValueError("Invalid xacro parent scope")
        target = {"parent": parent, "global": self.root}.get(child.get("scope", ""), scope)
        if child.get("value") is not None:
            value = _number(self._subst(child.attrib["value"], scope))
            target[child.attrib["name"]] = value
            scope[child.attrib["name"]] = value
        elif child.get("default") is not None:
            target.setdefault(child.attrib["name"], _number(self._subst(child.attrib["default"], scope)))
        else:  # block property
            blocks[child.attrib["name"]] = child

    def _call(self, name: str, child: ET.Element, scope: Scope, blocks: Blocks) -> list[ET.Element]:
        params, body = self.macros[name]
        local: Scope = {**scope, "__parent__": scope}
        local_blocks = blocks.copy()
        call_children = [c for c in child if isinstance(c.tag, str)]
        for pname, default, is_block, inherit in params:
            if is_block:
                local_blocks[pname] = call_children.pop(0)
                continue
            if child.get(pname) is None and inherit and pname in scope:
                local[pname] = scope[pname]
                continue
            raw = child.get(pname, default)
            if raw is None:
                raise ValueError(f"macro {name}: missing parameter {pname}")
            local[pname] = _number(self._subst(raw, scope))
        return self._children(body, local, local_blocks)

    def _children(self, elem: ET.Element, scope: Scope, blocks: Blocks) -> list[ET.Element]:
        out = []
        for child in elem:
            if not isinstance(child.tag, str):  # comments
                continue
            if not _is_xacro(child.tag):
                if child.tag in SKIPPED_TAGS:
                    continue
                new = ET.Element(child.tag, {k: self._str(v, scope) for k, v in child.attrib.items()})
                new.text = child.text
                new.extend(self._children(child, scope, blocks))
                out.append(new)
                continue
            out.extend(self._expand_directive(child, scope, blocks))
        return out

    def _expand_directive(self, child: ET.Element, scope: Scope, blocks: Blocks) -> list[ET.Element]:
        out: list[ET.Element] = []
        kind = _local(child.tag)
        if kind == "include":
            inc = ET.parse(self._str(child.attrib["filename"], scope)).getroot()
            out.extend(self._children(inc, scope, blocks))
        elif kind == "arg":
            self.args.setdefault(child.attrib["name"], self._dollar(child.get("default", ""), scope))
        elif kind == "property":
            self._property(child, scope, blocks)
        elif kind == "macro":
            self.macros[child.attrib["name"]] = (self._parse_params(child.get("params", "")), child)
        elif kind in ("if", "unless"):
            if _truth(self._subst(child.attrib["value"], scope)) == (kind == "if"):
                out.extend(self._children(child, scope, blocks))
        elif kind == "insert_block":
            block = blocks[self._str(child.attrib["name"], scope)]
            # block property: insert its content; block parameter: insert the element itself
            out.extend(self._children(block if _is_xacro(block.tag) else _wrap_elem(block), scope, blocks))
        elif kind == "call" or kind in self.macros:
            name = self._str(child.attrib["macro"], scope) if kind == "call" else kind
            out.extend(self._call(name, child, scope, blocks))
        elif kind in ("element", "attribute"):
            raise ValueError(f"unsupported xacro element <{kind}>")
        else:
            raise ValueError(f"unknown xacro macro or element <{kind}>")
        return out


def _wrap_elem(block: ET.Element) -> ET.Element:
    """A block parameter is a single element; wrap it so _children() yields the element itself."""
    w = ET.Element("wrap")
    w.append(block)
    return w


def _fmt(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return repr(v) if isinstance(v, float) else str(v)
