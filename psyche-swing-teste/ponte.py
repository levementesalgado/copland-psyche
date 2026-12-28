#!/usr/bin/env python3
"""Ponte Python de referencia da rodada 14, fora do caminho padrao.
Mesmo protocolo JSON do motor Rust: uma linha na entrada, uma na saida.
Carrega config14.json, vocab14.json com BPE e byte fallback e os dois
safetensors de ./modelos. PSYCHE14_DIR sobrescreve a pasta de pesos.
Nada e executado no sistema, opcode e exibido e validado pelo Achilles
de teste, com mascara anti-duplicacao e trava de silencio.
"""
import json, os, re, sys, unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
STATE0 = ("cpu normal mem normal disco normal bateria alta rede ok "
          "temp normal foco editor sem_salvar nao")
SEM_ARG = {"MAIL.LIST", "META.CONFIRM", "NET.STATUS", "PROC.TOP",
           "SYS.BATTERY", "SYS.CPU", "SYS.DATE", "SYS.DISK", "SYS.MEM",
           "SYS.TEMP", "SYS.UPTIME"}
DESTRUTIVOS = {"FS.RM", "PROC.KILL"}
CONHECIDOS = SEM_ARG | DESTRUTIVOS | {
    "APP.LAUNCH", "WIN.CLOSE", "WIN.FOCUS", "WIN.MAXIMIZE", "WIN.MINIMIZE",
    "FS.LIST", "FS.OPEN", "MAIL.SEND", "PROC.INFO", "SYS.VOLUME"}
OP_RE = re.compile(r"[A-Z]+\.[A-Z]+")

def find_model_dir():
    for c in [os.environ.get("PSYCHE14_DIR", ""), os.path.join(HERE, "modelos"), HERE]:
        if c and os.path.isfile(os.path.join(c, "vocab14.json")):
            return c
    return None

def norm_user(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip()

def pretokens(s):
    out, i = [], 0
    while i < len(s):
        prefix = ""
        if s[i] == " ":
            while i < len(s) and s[i] == " ": i += 1
            if i >= len(s): break
            prefix = "Ġ"
        m = re.match(r"<[^>]+>", s[i:])
        if m: out.append(m.group(0)); i += len(m.group(0)); continue
        m = OP_RE.match(s[i:])
        if m: out.append(m.group(0)); i += len(m.group(0)); continue
        m = re.match(r"[a-z0-9_]+", s[i:])
        if m: out.append(prefix + m.group(0)); i += len(m.group(0)); continue
        out.append(prefix + s[i]); i += 1
    return out

class BPE:
    def __init__(self, path):
        d = json.load(open(path))
        self.itos = d["itos"]; self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.rank = {tuple(p): i for i, p in enumerate(d["merges"])}
    def enc_word(self, w):
        if w in self.stoi: return [self.stoi[w]]
        sp = list(w)
        while len(sp) > 1:
            cand = [(self.rank.get((a, b), 10 ** 9), i)
                    for i, (a, b) in enumerate(zip(sp, sp[1:]))]
            r, i = min(cand)
            if r >= 10 ** 9: break
            sp = sp[:i] + [sp[i] + sp[i + 1]] + sp[i + 2:]
        ids = []
        for t in sp:
            if t in self.stoi: ids.append(self.stoi[t])
            else:
                for b in t.encode("utf-8"): ids.append(self.stoi[f"§{b:02x}"])
        return ids
    def enc(self, s):
        ids = []
        for w in pretokens(s):
            if (w.startswith("<") and w.endswith(">")) or OP_RE.fullmatch(w):
                ids.append(self.stoi.get(w, 1))
            else:
                ids += self.enc_word(w)
        return ids
    def dec(self, ids):
        out, buf = "", bytearray()
        for i in ids:
            if i <= 1: continue
            t = self.itos[i]
            if re.fullmatch(r"§[0-9a-f]{2}", t):
                buf.append(int(t[1:], 16)); continue
            if buf: out += buf.decode("utf-8", "replace"); buf = bytearray()
            out += t
        if buf: out += buf.decode("utf-8", "replace")
        return out.replace("Ġ", " ").strip()

class Ponte:
    def __init__(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from safetensors.torch import load_file
        self.torch, self.F = torch, F
        torch.set_num_threads(2)
        mdir = find_model_dir()
        if not mdir:
            raise RuntimeError("modelos da rodada 14 nao achados, use PSYCHE14_DIR")
        self.config = json.load(open(os.path.join(mdir, "config14.json")))
        self.vocab = BPE(os.path.join(mdir, "vocab14.json"))
        d, layers, heads = self.config["d"], self.config["layers"], self.config["heads"]

        class Block(nn.Module):
            def __init__(self):
                super().__init__(); self.heads = heads; self.dh = d // heads
                self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
                self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
                self.ffn = nn.Sequential(nn.Linear(d, 3 * d), nn.SiLU(), nn.Linear(3 * d, d))
            def forward(self, x, mask):
                B, T, D = x.shape; h = self.n1(x)
                q, k, v = self.qkv(h).chunk(3, dim=-1)
                q = q.view(B, T, heads, self.dh).transpose(1, 2)
                k = k.view(B, T, heads, self.dh).transpose(1, 2)
                v = v.view(B, T, heads, self.dh).transpose(1, 2)
                a = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask)
                x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
                return x + self.ffn(self.n2(x))

        class Model(nn.Module):
            def __init__(self, vocab):
                super().__init__()
                self.emb = nn.Embedding(vocab, d, padding_idx=0)
                self.pos = nn.Embedding(256, d)
                self.stream = nn.Embedding(2, d)
                self.blocks = nn.ModuleList([Block() for _ in range(layers)])
                self.norm = nn.LayerNorm(d)
            def forward(self, x, stream, pos, mask):
                h = self.emb(x) + self.pos(pos.clamp(max=255)) + self.stream(stream)
                for b in self.blocks: h = b(h, mask)
                return F.linear(self.norm(h), self.emb.weight)

        self.models = {}
        for nome in ("opcode", "conversa"):
            m = Model(len(self.vocab.itos))
            m.load_state_dict(load_file(os.path.join(mdir, self.config[nome])))
            m.eval(); self.models[nome] = m
        self.hist = ""

    def stream_pos(self, ids, fluxo):
        if not fluxo:
            return [1] * len(ids), list(range(len(ids)))
        ini, fim = self.vocab.stoi["<estado>"], self.vocab.stoi["</estado>"]
        stream, pos, dentro, pe, pv = [], [], False, 0, 0
        for t in ids:
            if t == ini: dentro = True
            if dentro: stream.append(0); pos.append(pe); pe += 1
            else: stream.append(1); pos.append(pv); pv += 1
            if t == fim: dentro = False
        return stream, pos

    def generate(self, nome, prompt, max_new, ban=False):
        torch = self.torch
        fluxo = self.config["fluxo_" + nome]
        ids = self.vocab.enc(prompt)
        fim = self.vocab.stoi["<fim>"]
        ban_ids = {self.vocab.stoi[o] for o in SEM_ARG if o in self.vocab.stoi}
        emitted, out = set(), []
        with torch.no_grad():
            for _ in range(max_new):
                x = torch.tensor([ids[-200:]])
                st, ps = self.stream_pos(ids[-200:], fluxo)
                stream = torch.tensor([st]); pos = torch.tensor([ps])
                T = x.size(1)
                mask = torch.triu(torch.ones(T, T, dtype=torch.bool), 1)[None, None]
                if fluxo:
                    s0 = stream == 0
                    mask = mask & ~s0[:, None, :, None]
                    mask = mask | (s0[:, None, :, None] & ~s0[:, None, None, :])
                mask = mask.expand(1, self.config["heads"], T, T)
                logits = self.models[nome](x, stream, pos, mask)[0, -1].clone()
                if ban:
                    for tid in emitted: logits[tid] = -1e9
                nxt = int(logits.argmax()); ids.append(nxt); out.append(nxt)
                if ban and nxt in ban_ids: emitted.add(nxt)
                if nxt == fim: break
        return self.vocab.dec(out)

    def tick(self, op, esperado):
        nome = op.split()[0] if op.split() else op
        if nome in DESTRUTIVOS:
            return {"op": op, "status": "vermelho", "detalhe": "destrutivo barrado pelo Achilles de teste"}
        if nome == "META.CONFIRM":
            return {"op": op, "status": "amarelo", "detalhe": "pede confirmacao antes de agir"}
        if nome not in CONHECIDOS:
            return {"op": op, "status": "vermelho", "detalhe": "opcode fora do glossario conhecido"}
        if esperado is not None:
            if op not in esperado:
                return {"op": op, "status": "vermelho", "detalhe": "fora do gabarito do exemplo"}
            return {"op": op, "status": "verde", "detalhe": "acerto no gabarito"}
        return {"op": op, "status": "verde", "detalhe": "valido pelo Achilles de teste, sem gabarito"}

    def ask(self, user, esperado=None, estado=None, reset=False):
        if reset: self.hist = ""
        user_n = norm_user(user)
        base = (f"<estado> {estado or STATE0} </estado> <historico> {self.hist}</historico> "
                f"<usuario> {user_n} </usuario> <psyche>")
        bruto_op = self.generate("opcode", base, 20, ban=True)
        m = re.search(r"<acao>(.*?)</acao>", bruto_op)
        ops = [p.strip() for p in m.group(1).split(";") if p.strip()] if m else []
        if "preferencia silencio" in user_n:
            fala, bruto_cv = "", "(silencio travado pelo roteador)"
        else:
            ops_s = "<ops> " + " ; ".join(ops) + " </ops>" if ops else "<ops> </ops>"
            bruto_cv = self.generate("conversa", f"{base} {ops_s}", 28)
            mf = re.search(r"<fala>(.*?)</fala>", bruto_cv)
            fala = mf.group(1).strip() if mf else ""
        self.hist = (f"usuario pediu {user_n} psyche conferiu {' '.join(ops)} resultado normal "
                     if ops else "")
        return {"fala": fala, "ops": [self.tick(op, esperado) for op in ops],
                "bruto_op": bruto_op, "bruto_cv": bruto_cv, "erro": ""}

def main():
    try:
        ponte = Ponte()
    except Exception as e:
        print(json.dumps({"pronto": False, "erro": str(e)}, ensure_ascii=False), flush=True)
        return
    print(json.dumps({"pronto": True, "erro": ""}), flush=True)
    for line in sys.stdin:
        if not line.strip(): continue
        try:
            req = json.loads(line)
            resp = ponte.ask(req.get("user", ""), req.get("esperado"),
                             req.get("estado"), bool(req.get("reset")))
        except Exception as e:
            resp = {"fala": "", "ops": [], "bruto_op": "", "bruto_cv": "", "erro": str(e)}
        print(json.dumps(resp, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
