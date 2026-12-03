"""G001 — computational substrate.

The substrate is what the developer provides. Everything in this file is an
innate property of the system and is NOT an acquired ability:

  * two binary data inputs per tick: s (signal flag) and d (data bit);
  * 0..N hidden nodes, each a general two-input Boolean function (one of the
    16 truth tables) over two wires; a wire is an input (s, d) or a node;
    self-loops and cycles are allowed;
  * synchronous update: at tick t every node reads the CURRENT inputs s(t), d(t)
    and the PREVIOUS node values n(t-1); then all nodes update at once;
  * the output at tick t is a selected wire: a current input or an UPDATED node
    value n(t);
  * all node values are zero at the start of a stream.

Wires are numbered: 0 = s, 1 = d, 2+i = node i.
LUT encoding: 4-bit integer; out = (lut >> (2*a + b)) & 1, where a and b are
the values on the node's first and second input.
"""

import json

S = 0
D = 1


def node_wire(i):
    return 2 + i


# Names for readability only. Row index = 2*a + b, i.e. bit0=f(0,0), bit1=f(0,1),
# bit2=f(1,0), bit3=f(1,1).
LUT_NAMES = {
    0b0000: "0",
    0b0001: "nor(a,b)",
    0b0010: "not a and b",
    0b0011: "not a",
    0b0100: "a and not b",
    0b0101: "not b",
    0b0110: "a xor b",
    0b0111: "nand(a,b)",
    0b1000: "a and b",
    0b1001: "a xnor b",
    0b1010: "b",
    0b1011: "a -> b",
    0b1100: "a",
    0b1101: "b -> a",
    0b1110: "a or b",
    0b1111: "1",
}


def lut_str(lut):
    """Truth table as 4 bits f(0,0) f(0,1) f(1,0) f(1,1), most recent first in text."""
    return "".join(str((lut >> i) & 1) for i in range(4))


class Structure:
    """Frozen computational organisation: nodes + output wire. No dynamic state."""

    def __init__(self, nodes=None, output=D):
        self.nodes = [(int(a), int(b), int(lut)) for (a, b, lut) in (nodes or [])]
        self.output = int(output)

    @property
    def n_nodes(self):
        return len(self.nodes)

    def n_wires(self):
        return 2 + len(self.nodes)

    def copy(self):
        return Structure(self.nodes, self.output)

    def validate(self):
        k = len(self.nodes)
        for (a, b, lut) in self.nodes:
            if not (0 <= a < 2 + k and 0 <= b < 2 + k and 0 <= lut < 16):
                raise ValueError("bad node %r" % ((a, b, lut),))
        if not (0 <= self.output < 2 + k):
            raise ValueError("bad output %r" % (self.output,))
        return self

    def to_json(self):
        return {"nodes": [{"in": [a, b], "lut": lut} for (a, b, lut) in self.nodes],
                "output": self.output}

    @staticmethod
    def from_json(d):
        return Structure([(n["in"][0], n["in"][1], n["lut"]) for n in d["nodes"]], d["output"]).validate()

    def wire_name(self, w):
        if w == S:
            return "s"
        if w == D:
            return "d"
        return "n%d" % (w - 2)

    def describe(self):
        if not self.nodes:
            return "out=%s" % self.wire_name(self.output)
        parts = []
        for i, (a, b, lut) in enumerate(self.nodes):
            parts.append("n%d=(%s,%s) lut=%s [%s]" % (i, self.wire_name(a), self.wire_name(b),
                                                     lut_str(lut), LUT_NAMES.get(lut, "?")))
        parts.append("out=%s" % self.wire_name(self.output))
        return "; ".join(parts)

    def compact(self):
        if not self.nodes:
            return "out=%s" % self.wire_name(self.output)
        return " ".join("n%d=(%s,%s,%s)" % (i, self.wire_name(a), self.wire_name(b), lut_str(lut))
                        for i, (a, b, lut) in enumerate(self.nodes)) + " out=%s" % self.wire_name(self.output)

    @staticmethod
    def from_compact(s):
        """Inverse of compact()."""
        wname = {"s": S, "d": D}
        nodes = []
        out = None
        for tok in s.split():
            if tok.startswith("out="):
                out = wname.get(tok[4:])
                if out is None:
                    out = 2 + int(tok[5:])
            else:
                name, rest = tok.split("=", 1)
                a, b, l = rest.strip("()").split(",")
                wname[name] = 2 + int(name[1:])
                wa = wname.get(a, 2 + int(a[1:]) if a.startswith("n") else None)
                wb = wname.get(b, 2 + int(b[1:]) if b.startswith("n") else None)
                nodes.append((wa, wb, int(l[::-1], 2)))  # lut_str is bit0-first
        return Structure(nodes, out).validate()


class System:
    """A Structure plus its dynamic state (one bit per node)."""

    def __init__(self, structure):
        structure.validate()
        self.st = structure
        self.state = [0] * len(structure.nodes)

    def reset(self):
        self.state = [0] * len(self.st.nodes)

    def zero_state(self):
        for i in range(len(self.state)):
            self.state[i] = 0

    def step(self, s, d):
        """One tick. Returns the output bit for this tick."""
        nodes = self.st.nodes
        st = self.state
        # previous node values are what nodes read; current inputs are read directly
        prev = (s, d) + tuple(st)
        new = tuple((lut >> (2 * prev[a] + prev[b])) & 1 for (a, b, lut) in nodes)
        self.state = list(new)
        cur = (s, d) + new
        return cur[self.st.output]
