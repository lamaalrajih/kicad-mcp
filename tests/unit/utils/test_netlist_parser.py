"""Connections returned to the MCP netlist tools."""

from pathlib import Path
from subprocess import CompletedProcess

from kicad_mcp import config
from kicad_mcp.utils import netlist_parser, secure_subprocess

SCHEMATIC = """
(kicad_sch
  (lib_symbols (symbol "Device:R" (property "Reference" "R") (symbol "R_1_1")))
  (symbol (lib_id "Device:R") (at 40 50 90)
    (property "Reference" "R1")
    (pin "1" (uuid "abcd"))))
"""

NETLIST = """
<export>
  <components>
    <comp ref="R1">
      <value>10k</value>
      <fields><field name="Footprint">0603</field><field name="MPN">ABC</field></fields>
      <footprint>0603</footprint>
      <libsource lib="Device" part="R"/>
    </comp>
    <comp ref="R2"><value>1k</value><libsource lib="Device" part="R"/></comp>
  </components>
  <libparts>
    <libpart lib="Device" part="R"><pins><pin num="1" name="IN"/></pins></libpart>
  </libparts>
  <nets>
    <net name="/sheet/SENSE"><node ref="R1" pin="1"/><node ref="R2" pin="1"/></net>
  </nets>
</export>
"""


def test_extracts_connected_pins_and_sheet_components(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "KICAD_USER_DIR", str(tmp_path))
    schematic = tmp_path / "test circuit.kicad_sch"
    schematic.write_text(SCHEMATIC)
    output = None

    def export(args, **kwargs):
        nonlocal output
        assert args[:3] == ["sch", "export", "netlist"]
        assert args[args.index("--format") + 1] == "kicadxml"
        assert args[-1] == str(schematic)
        output = Path(args[args.index("--output") + 1])
        output.write_text(NETLIST)
        return CompletedProcess(args, 0)

    monkeypatch.setattr(secure_subprocess, "run_kicad_command", export)
    result = netlist_parser.extract_netlist(str(schematic))

    assert result["nets"] == {
        "/sheet/SENSE": [{"component": "R1", "pin": "1"}, {"component": "R2", "pin": "1"}]
    }
    assert set(result["components"]) == {"R1", "R2"}
    assert result["components"]["R1"]["position"] == {"x": 40, "y": 50, "angle": 90}
    assert result["components"]["R2"]["pins"] == [{"num": "1", "name": "IN"}]
    assert result["components"]["R1"]["properties"] == {"MPN": "ABC"}
    assert result["components"]["R1"]["footprint"] == "0603"
    assert result["components"]["R1"]["pins"] is not result["components"]["R2"]["pins"]
    assert result["components"]["R2"]["lib_id"] == "Device:R"
    assert not output.exists()


def test_failed_export_is_not_an_empty_success(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "KICAD_USER_DIR", str(tmp_path))
    schematic = tmp_path / "broken.kicad_sch"
    schematic.write_text(SCHEMATIC)

    def fail(args, **kwargs):
        return CompletedProcess(args, 3, stderr="Unable to load schematic")

    monkeypatch.setattr(secure_subprocess, "run_kicad_command", fail)
    result = netlist_parser.extract_netlist(str(schematic))
    assert "Unable to load schematic" in result["error"]
