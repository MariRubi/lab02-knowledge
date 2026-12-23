import json
import re
import sys

CITATION = re.compile(r"\[\[([^\]]+)\]\]")
SOURCE = re.compile(r'source="\[\[([^\]]+)\]\]"')


def check_citations(answer: str | None, observations: list[str]) -> dict:
    cited = CITATION.findall(answer or "")
    sources = {s for obs in observations for s in SOURCE.findall(obs or "")}
    titles = {s.split("#")[0] for s in sources}
    valid = [c for c in cited if c in sources or c.split("#")[0] in titles]
    return {"cited": len(cited), "valid": len(valid),
            "invalid": sorted(set(cited) - set(valid)),
            "grounded": bool(cited) and len(valid) == len(cited)}


def main() -> None:
    with open(sys.argv[1], encoding="utf-8") as f:
        data = json.load(f)
    observations = [r["observation"] for r in data["trace"] if r.get("observation")]
    print(json.dumps(check_citations(data["final_answer"], observations),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
