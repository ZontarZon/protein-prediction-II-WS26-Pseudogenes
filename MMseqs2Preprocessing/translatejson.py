import json
import xml.etree.ElementTree as ET
from pathlib import Path


def parse_value(value):
    if value is None:
        return None

    try:
        return int(value)
    except ValueError:
        pass

    try:
        return float(value)
    except ValueError:
        return value


def parse_element(element):
    result = {
        key: parse_value(value)
        for key, value in element.attrib.items()
    }

    children = list(element)

    if not children:
        if not result:
            return parse_value(element.text)

        if element.text is not None:
            result["text"] = parse_value(element.text)

        return result

    for child in children:
        tag = child.tag.split("}")[-1]
        value = parse_element(child)

        if tag in ("hit", "alignment", "sequence", "database"):
            result.setdefault(tag, []).append(value)
        elif tag in result:
            if not isinstance(result[tag], list):
                result[tag] = [result[tag]]
            result[tag].append(value)
        else:
            result[tag] = value

    return result


def load_xml(path):
    root = ET.parse(path).getroot()
    return parse_element(root)


def convert_xml(path, output_path=None):
    path = Path(path)
    output_path = Path(output_path or path.with_suffix(".json"))

    data = load_xml(path)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    return data


def convert_folder(folder):
    for path in Path(folder).rglob("*.xml"):
        convert_xml(path)
        print(f"Converted: {path}")


if __name__ == "__main__":
    convert_folder("./blast_results/")