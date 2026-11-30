"""Append one tab-separated row to a results log, so loops never need heredocs or shell redirects.

Usage (one simple command, no shell features):
  /Users/eirikalb/git/ecommerce-machine-learning/.venv/bin/python /Users/eirikalb/git/ecommerce-machine-learning/autoresearch/tools/append_row.py <tsv path> <field1> <field2> ...

The number of fields must match the file's header; tabs and newlines inside fields are replaced with spaces.
Also supports: append_row.py <tsv> --set-status <row number, 1-based after header> <new status>
"""
import sys


def main():
    path, rest = sys.argv[1], sys.argv[2:]
    with open(path) as f:
        lines = f.read().rstrip("\n").split("\n")
    head = lines[0].split("\t")
    if rest and rest[0] == "--set-status":
        row, status = int(rest[1]), rest[2]
        fields = lines[row].split("\t")
        fields[head.index("status")] = status
        lines[row] = "\t".join(fields)
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"row {row} status -> {status}")
        return
    fields = [x.replace("\t", " ").replace("\n", " ") for x in rest]
    if len(fields) != len(head):
        sys.exit(f"expected {len(head)} fields ({', '.join(head)}), got {len(fields)}")
    with open(path, "a") as f:
        f.write("\t".join(fields) + "\n")
    print(f"appended row {len(lines)} to {path}")


if __name__ == "__main__":
    main()
