"""
KiCad schematic netlist extraction utilities.
"""

from collections import defaultdict
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any
from xml.etree.ElementTree import Element

from defusedxml.ElementTree import parse as parse_xml  # type: ignore[import-untyped]

from kicad_mcp import config
from kicad_mcp.utils import secure_subprocess
from kicad_mcp.utils.path_validator import PathValidator, get_default_validator


class SchematicParser:
    """Parser for KiCad schematic files to extract netlist information."""

    def __init__(self, schematic_path: str):
        """Initialize the schematic parser.

        Args:
            schematic_path: Path to the KiCad schematic file (.kicad_sch)
        """
        validator = PathValidator(
            {
                *get_default_validator().trusted_roots,
                config.KICAD_USER_DIR,
                *config.ADDITIONAL_SEARCH_PATHS,
            }
        )
        self.schematic_path = validator.validate_kicad_file(schematic_path, "schematic")
        self.content = Path(self.schematic_path).read_text(encoding="utf-8")
        self.components: list[dict[str, Any]] = []
        self.labels: list[dict[str, Any]] = []
        self.wires: list[dict[str, Any]] = []
        self.junctions: list[dict[str, Any]] = []
        self.no_connects: list[dict[str, Any]] = []
        self.power_symbols: list[dict[str, Any]] = []
        self.hierarchical_labels: list[dict[str, Any]] = []
        self.global_labels: list[dict[str, Any]] = []

        self.nets: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.component_pins: dict[tuple[str, str], str] = {}

        self.component_info: dict[str, dict[str, Any]] = {}

    def parse(self) -> dict[str, Any]:
        """Parse the schematic to extract netlist information.

        Returns:
            Dictionary with parsed netlist information
        """
        print("Starting schematic parsing")
        
        # Extract wires
        self._extract_wires()
        
        # Extract junctions
        self._extract_junctions()
        
        # Extract labels
        self._extract_labels()
        
        # Extract power symbols
        self._extract_power_symbols()
        
        # Extract no-connects
        self._extract_no_connects()
        
        netlist = self._export_netlist()
        self._extract_components(netlist)
        self._build_netlist(netlist)
        
        # Create result
        result = {
            "components": self.component_info,
            "nets": dict(self.nets),
            "labels": self.labels,
            "wires": self.wires,
            "junctions": self.junctions,
            "power_symbols": self.power_symbols,
            "component_count": len(self.component_info),
            "net_count": len(self.nets)
        }
        
        print(f"Schematic parsing complete: found {len(self.component_info)} components and {len(self.nets)} nets")
        return result

    def _extract_s_expressions(self, pattern: str) -> list[str]:
        """Extract all matching S-expressions from the schematic content.
        
        Args:
            pattern: Regex pattern to match the start of S-expressions
            
        Returns:
            List of matching S-expressions
        """
        matches = []
        positions = []
        
        # Find all starting positions of matches
        for match in re.finditer(pattern, self.content):
            positions.append(match.start())
        
        # Extract full S-expressions for each match
        for pos in positions:
            # Start from the matching position
            current_pos = pos
            depth = 0
            s_exp = ""
            
            # Extract the full S-expression by tracking parentheses
            while current_pos < len(self.content):
                char = self.content[current_pos]
                s_exp += char
                
                if char == '(':
                    depth += 1
                elif char == ')':
                    depth -= 1
                    if depth == 0:
                        # Found the end of the S-expression
                        break

                current_pos += 1

            matches.append(s_exp)

        return matches

    def _export_netlist(self) -> Element:
        """Ask KiCad to resolve connectivity, including shared labels and child sheets."""
        with TemporaryDirectory(prefix="kicad_mcp_") as directory:
            output = Path(directory) / "netlist.xml"
            result = secure_subprocess.run_kicad_command(
                [
                    "sch",
                    "export",
                    "netlist",
                    "--format",
                    "kicadxml",
                    "--output",
                    str(output),
                    self.schematic_path,
                ]
            )
            if result.returncode:
                detail = (result.stderr or result.stdout or "").strip()
                raise RuntimeError(f"KiCad netlist export failed ({result.returncode}): {detail}")
            root: Element = parse_xml(output).getroot()
            return root

    def _extract_components(self, netlist: Element) -> None:
        """Keep sheet positions alongside the components and pin names exported by KiCad."""
        parts = {
            (part.attrib["lib"], part.attrib["part"]): part.findall("pins/pin")
            for part in netlist.findall("libparts/libpart")
        }
        for item in netlist.findall("components/comp"):
            ref = item.attrib["ref"]
            component: dict[str, Any] = {"reference": ref, "value": item.findtext("value", "")}
            source = item.find("libsource")
            if source is not None:
                lib, part = source.attrib["lib"], source.attrib["part"]
                component["lib_id"] = f"{lib}:{part}"
                component["pins"] = [
                    {"num": pin.attrib["num"], "name": pin.get("name", "")}
                    for pin in parts.get((lib, part), [])
                ]
            if footprint := item.findtext("footprint"):
                component["footprint"] = footprint
            fields = {
                field.attrib["name"]: field.text
                for field in item.findall("fields/field")
                if field.text and field.attrib["name"] not in {"Reference", "Value", "Footprint"}
            }
            if fields:
                component["properties"] = fields
            self.component_info[ref] = component
            self.components.append(component)

        # Netlists omit coordinates. Only placed symbols have a lib_id.
        for symbol in self._extract_s_expressions(r"\(symbol\s+\(lib_id\s+"):
            ref_match = re.search(r'\(property\s+"Reference"\s+"([^"]+)"', symbol)
            pos = re.search(r"\(at\s+([\d.-]+)\s+([\d.-]+)(?:\s+([\d.-]+))?\)", symbol)
            if ref_match and pos and ref_match[1] in self.component_info:
                self.component_info[ref_match[1]]["position"] = {
                    "x": float(pos[1]),
                    "y": float(pos[2]),
                    "angle": float(pos[3] or 0),
                }

    def _extract_wires(self) -> None:
        """Extract wire information from schematic."""
        print("Extracting wires")
        
        # Extract all wire expressions
        wires = self._extract_s_expressions(r'\(wire\s+')
        
        for wire in wires:
            # Extract the wire coordinates
            pts_match = re.search(r'\(pts\s+\(xy\s+([\d\.-]+)\s+([\d\.-]+)\)\s+\(xy\s+([\d\.-]+)\s+([\d\.-]+)\)\)', wire)
            if pts_match:
                self.wires.append({
                    'start': {
                        'x': float(pts_match.group(1)),
                        'y': float(pts_match.group(2))
                    },
                    'end': {
                        'x': float(pts_match.group(3)),
                        'y': float(pts_match.group(4))
                    }
                })
        
        print(f"Extracted {len(self.wires)} wires")

    def _extract_junctions(self) -> None:
        """Extract junction information from schematic."""
        print("Extracting junctions")
        
        # Extract all junction expressions
        junctions = self._extract_s_expressions(r'\(junction\s+')
        
        for junction in junctions:
            # Extract the junction coordinates
            xy_match = re.search(r'\(junction\s+\(xy\s+([\d\.-]+)\s+([\d\.-]+)\)\)', junction)
            if xy_match:
                self.junctions.append({
                    'x': float(xy_match.group(1)),
                    'y': float(xy_match.group(2))
                })
        
        print(f"Extracted {len(self.junctions)} junctions")

    def _extract_labels(self) -> None:
        """Extract label information from schematic."""
        print("Extracting labels")
        
        # Extract local labels
        local_labels = self._extract_s_expressions(r'\(label\s+')
        
        for label in local_labels:
            # Extract label text and position
            label_match = re.search(r'\(label\s+"([^"]+)"\s+\(at\s+([\d\.-]+)\s+([\d\.-]+)(\s+[\d\.-]+)?\)', label)
            if label_match:
                self.labels.append({
                    'type': 'local',
                    'text': label_match.group(1),
                    'position': {
                        'x': float(label_match.group(2)),
                        'y': float(label_match.group(3)),
                        'angle': float(label_match.group(4).strip() if label_match.group(4) else 0)
                    }
                })
        
        # Extract global labels
        global_labels = self._extract_s_expressions(r'\(global_label\s+')
        
        for label in global_labels:
            # Extract global label text and position
            label_match = re.search(r'\(global_label\s+"([^"]+)"\s+\(shape\s+([^\s\)]+)\)\s+\(at\s+([\d\.-]+)\s+([\d\.-]+)(\s+[\d\.-]+)?\)', label)
            if label_match:
                self.global_labels.append({
                    'type': 'global',
                    'text': label_match.group(1),
                    'shape': label_match.group(2),
                    'position': {
                        'x': float(label_match.group(3)),
                        'y': float(label_match.group(4)),
                        'angle': float(label_match.group(5).strip() if label_match.group(5) else 0)
                    }
                })
        
        # Extract hierarchical labels
        hierarchical_labels = self._extract_s_expressions(r'\(hierarchical_label\s+')
        
        for label in hierarchical_labels:
            # Extract hierarchical label text and position
            label_match = re.search(r'\(hierarchical_label\s+"([^"]+)"\s+\(shape\s+([^\s\)]+)\)\s+\(at\s+([\d\.-]+)\s+([\d\.-]+)(\s+[\d\.-]+)?\)', label)
            if label_match:
                self.hierarchical_labels.append({
                    'type': 'hierarchical',
                    'text': label_match.group(1),
                    'shape': label_match.group(2),
                    'position': {
                        'x': float(label_match.group(3)),
                        'y': float(label_match.group(4)),
                        'angle': float(label_match.group(5).strip() if label_match.group(5) else 0)
                    }
                })
        
        print(f"Extracted {len(self.labels)} local labels, {len(self.global_labels)} global labels, and {len(self.hierarchical_labels)} hierarchical labels")

    def _extract_power_symbols(self) -> None:
        """Extract power symbol information from schematic."""
        print("Extracting power symbols")
        
        # Extract all power symbol expressions
        power_symbols = self._extract_s_expressions(r'\(symbol\s+\(lib_id\s+"power:')
        
        for symbol in power_symbols:
            # Extract power symbol type and position
            type_match = re.search(r'\(lib_id\s+"power:([^"]+)"\)', symbol)
            pos_match = re.search(r'\(at\s+([\d\.-]+)\s+([\d\.-]+)(\s+[\d\.-]+)?\)', symbol)
            
            if type_match and pos_match:
                self.power_symbols.append({
                    'type': type_match.group(1),
                    'position': {
                        'x': float(pos_match.group(1)),
                        'y': float(pos_match.group(2)),
                        'angle': float(pos_match.group(3).strip() if pos_match.group(3) else 0)
                    }
                })
        
        print(f"Extracted {len(self.power_symbols)} power symbols")

    def _extract_no_connects(self) -> None:
        """Extract no-connect information from schematic."""
        print("Extracting no-connects")
        
        # Extract all no-connect expressions
        no_connects = self._extract_s_expressions(r'\(no_connect\s+')
        
        for no_connect in no_connects:
            # Extract the no-connect coordinates
            xy_match = re.search(r'\(no_connect\s+\(at\s+([\d\.-]+)\s+([\d\.-]+)\)', no_connect)
            if xy_match:
                self.no_connects.append({
                    'x': float(xy_match.group(1)),
                    'y': float(xy_match.group(2))
                })
        
        print(f"Extracted {len(self.no_connects)} no-connects")

    def _build_netlist(self, netlist: Element) -> None:
        """Index the exported nodes by net and by component pin."""
        for net in netlist.findall("nets/net"):
            name = net.attrib["name"]
            for node in net.findall("node"):
                ref, pin = node.attrib["ref"], node.attrib["pin"]
                self.nets[name].append({"component": ref, "pin": pin})
                self.component_pins[ref, pin] = name


def extract_netlist(schematic_path: str) -> dict[str, Any]:
    """Extract netlist information from a KiCad schematic file.
    
    Args:
        schematic_path: Path to the KiCad schematic file (.kicad_sch)
        
    Returns:
        Dictionary with netlist information
    """
    try:
        parser = SchematicParser(schematic_path)
        return parser.parse()
    except Exception as e:
        print(f"Error extracting netlist: {str(e)}")
        return {
            "error": str(e),
            "components": {},
            "nets": {},
            "component_count": 0,
            "net_count": 0
        }


def analyze_netlist(netlist_data: dict[str, Any]) -> dict[str, Any]:
    """Analyze netlist data to provide insights.
    
    Args:
        netlist_data: Dictionary with netlist information
        
    Returns:
        Dictionary with analysis results
    """
    results = {
        "component_count": netlist_data.get("component_count", 0),
        "net_count": netlist_data.get("net_count", 0),
        "component_types": defaultdict(int),
        "power_nets": []
    }
    
    # Analyze component types
    for ref in netlist_data.get("components", {}):
        # Extract component type from reference (e.g., R1 -> R)
        comp_type = re.match(r'^([A-Za-z_]+)', ref)
        if comp_type:
            results["component_types"][comp_type.group(1)] += 1
    
    # Identify power nets
    for net_name in netlist_data.get("nets", {}):
        if any(net_name.startswith(prefix) for prefix in ["VCC", "VDD", "GND", "+5V", "+3V3", "+12V"]):
            results["power_nets"].append(net_name)
    
    # Count pin connections
    total_pins = sum(len(pins) for pins in netlist_data.get("nets", {}).values())
    results["total_pin_connections"] = total_pins
    
    return results
