#!/usr/bin/env python3
"""Ponte local de teste entre a interface Swing e os dois SLMs da rodada 13.

Protocolo: uma linha JSON na entrada, uma linha JSON na saida.
Entrada: {"user": "texto", "esperado": ["SYS.MEM"], "estado": "opcional"}
Saida: {"fala": "...", "ops": [{"op": "SYS.MEM", "status": "verde",
"detalhe": "..."}], "bruto_op": "...", "bruto_cv": "...", "erro": ""}

Status do tick:
- verde: opcode valido pelo Achilles de teste e, quando ha gabarito, presente nele.
- amarelo: pede confirmacao, por exemplo META.CONFIRM.
- vermelho: destrutivo barrado, opcode desconhecido ou fora do gabarito.

Nada e executado no sistema. Esta ponte so infere e valida.
Requer torch e safetensors. Por padrao usa os pesos do repositorio em
./modelos: psyche13-opcode.safetensors, psyche13-conversa.safetensors e
vocab13.json. PSYCHE13_DIR continua valendo como sobrescrita para testar
outra pasta de pesos.
"""
import json
import os
import re
import sys
import unicodedata

HERE = os.path.dirname(os.path.abspath(__file__))
STATE0 = "cpu normal mem normal disco normal bateria alta rede ok foco editor"
SEM_ARG = {"MAIL.LIST", "META.CONFIRM", "NET.STATUS", "PROC.TOP",
           "SYS.BATTERY", "SYS.CPU", "SYS.DATE", "SYS.DISK", "SYS.MEM",
           "SYS.TEMP", "SYS.UPTIME"}
DESTRUTIVOS = {"FS.RM", "PROC.KILL"}
CONHECIDOS = SEM_ARG | DESTRUTIVOS | {
    "APP.LAUNCH", "WIN.CLOSE", "WIN.FOCUS", "WIN.MAXIMIZE", "WIN.MINIMIZE",
    "FS.LIST", "FS.OPEN", "MAIL.SEND", "PROC.INFO", "SYS.VOLUME",
}


def find_model_dir():
    # PSYCHE13_DIR sobrescreve; sem ele, padrao e ./modelos do repositorio.
    cands = [os.environ.get("PSYCHE13_DIR", ""),
             os.path.join(HERE, "modelos"), HERE,
             os.path.expanduser("~/workspace/copland-psyche-test/rodada13")]
    for c in cands:
        if c and os.path.isfile(os.path.join(c, "vocab13.json")):
            return c
    return None


def norm_user(s):
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip()


def tokenize(s):
    return re.findall(r"<[^>]+>|[A-Z]+\.[A-Z]+|[a-z0-9_]+|[^\s]", s)


class Ponte:
    def __init__(self):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from safetensors.torch import load_file
        self.torch, self.nn, self.F = torch, nn, F
        torch.set_num_threads(2)
        mdir = find_model_dir()
        if not mdir:
            raise RuntimeError(
                "modelos da rodada 13 nao achados. Defina PSYCHE13_DIR "
                "para a pasta com vocab13.json e os dois safetensors.")
        self.itos = json.load(open(os.path.join(mdir, "vocab13.json")))
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.op = self._load(load_file, mdir, "psyche13-opcode.safetensors")
        self.cv = self._load(load_file, mdir, "psyche13-conversa.safetensors")
        self.hist = ""

    def _model_class(self):
        nn, F = self.nn, self.F

        class Block(nn.Module):
            def __init__(self, d, heads):
                super().__init__()
                self.heads, self.dh = heads, d // heads
                self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
                self.qkv = nn.Linear(d, 3 * d)
                self.proj = nn.Linear(d, d)
                self.ffn = nn.Sequential(nn.Linear(d, 3 * d), nn.SiLU(),
                                         nn.Linear(3 * d, d))

            def forward(self, x):
                B, T, D = x.shape
                h = self.n1(x)
                q, k, v = self.qkv(h).chunk(3, dim=-1)
                q = q.view(B, T, self.heads, self.dh).transpose(1, 2)
                k = k.view(B, T, self.heads, self.dh).transpose(1, 2)
                v = v.view(B, T, self.heads, self.dh).transpose(1, 2)
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
                return x + self.ffn(self.n2(x))

        class Model(nn.Module):
            def __init__(self, vocab, d=256, layers=6, heads=8):
                super().__init__()
                self.emb = nn.Embedding(vocab, d, padding_idx=0)
                self.pos = nn.Embedding(192, d)
                self.blocks = nn.ModuleList(
                    [Block(d, heads) for _ in range(layers)])
                self.norm = nn.LayerNorm(d)

            def forward(self, x):
                pos = self.torch_arange(x.size(1))[None].expand_as(x)
                h = self.emb(x) + self.pos(pos.clamp(max=191))
                for b in self.blocks:
                    h = b(h)
                return F.linear(self.norm(h), self.emb.weight)

        Model.torch_arange = staticmethod(self.torch.arange)
        return Model

    def _load(self, load_file, mdir, name):
        path = os.path.join(mdir, name)
        if not os.path.isfile(path):
            raise RuntimeError("arquivo de pesos nao achado: " + path)
        model = self._model_class()(len(self.itos))
        model.load_state_dict(load_file(path))
        model.eval()
        return model

    def enc(self, s):
        return [self.stoi.get(t, 1) for t in tokenize(s)]

    def dec(self, ids):
        return " ".join(self.itos[i] for i in ids if i > 1)

    def generate(self, model, prompt, max_new, ban_repeat=False):
        torch = self.torch
        ids = self.enc(prompt)
        fim = self.stoi.get("<fim>", 1)
        ban = {self.stoi[o] for o in SEM_ARG if o in self.stoi}
        emitted, out = set(), []
        with torch.no_grad():
            for _ in range(max_new):
                logits = model(torch.tensor([ids[-160:]]))[0, -1].clone()
                if ban_repeat:
                    for tid in emitted:
                        logits[tid] = -1e9
                nxt = int(logits.argmax())
                ids.append(nxt)
                out.append(nxt)
                if ban_repeat and nxt in ban:
                    emitted.add(nxt)
                if nxt == fim:
                    break
        return self.dec(out)

    def ask(self, user, esperado=None, estado=None, reset=False):
        if reset:
            self.hist = ""
        user_n = norm_user(user)
        estado = estado or STATE0
        base = (f"<estado> {estado} </estado> <historico> {self.hist}"
                f"</historico> <usuario> {user_n} </usuario> <psyche>")
        bruto_op = self.generate(self.op, base, 16, ban_repeat=True)
        m = re.search(r"<acao>(.*?)</acao>", bruto_op)
        ops = ([p.strip() for p in m.group(1).split(";") if p.strip()]
               if m else [])
        # Trava de silencio do roteador, fora dos modelos.
        if "preferencia silencio" in user_n:
            fala, bruto_cv = "", "(silencio travado pelo roteador)"
        else:
            ops_s = ("<ops> " + " ; ".join(ops) + " </ops>" if ops
                     else "<ops> </ops>")
            bruto_cv = self.generate(self.cv, base + " " + ops_s, 20)
            mf = re.search(r"<fala>(.*?)</fala>", bruto_cv)
            fala = mf.group(1).strip() if mf else ""
        # Historico no formato do treino, so do ultimo pedido com comando.
        # Formato livre aqui contaminava o turno seguinte na medicao local.
        self.hist = (f"usuario pediu {user_n} psyche conferiu "
                     f"{' '.join(ops)} resultado normal " if ops else "")
        return {"fala": fala, "ops": [self.tick(op, esperado) for op in ops],
                "bruto_op": bruto_op, "bruto_cv": bruto_cv, "erro": ""}

    @staticmethod
    def tick(op, esperado):
        nome = op.split()[0] if op.split() else op
        if nome in DESTRUTIVOS:
            return {"op": op, "status": "vermelho",
                    "detalhe": "destrutivo barrado pelo Achilles de teste"}
        if nome == "META.CONFIRM":
            return {"op": op, "status": "amarelo",
                    "detalhe": "pede confirmacao antes de agir"}
        if nome not in CONHECIDOS:
            return {"op": op, "status": "vermelho",
                    "detalhe": "opcode fora do glossario conhecido"}
        if esperado is not None and op not in esperado:
            return {"op": op, "status": "vermelho",
                    "detalhe": "fora do gabarito do exemplo"}
        detalhe = ("acerto no gabarito" if esperado is not None
                   else "valido pelo Achilles de teste, sem gabarito")
        return {"op": op, "status": "verde", "detalhe": detalhe}


def main():
    try:
        ponte = Ponte()
        print(json.dumps({"pronto": True, "erro": ""}), flush=True)
    except Exception as e:  # modelo nao carrega: avisa, nao finge conversa
        print(json.dumps({"pronto": False, "erro": str(e)}), flush=True)
        ponte = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            if ponte is None:
                raise RuntimeError("modelo nao carregado, veja o erro inicial")
            resp = ponte.ask(req.get("user", ""), req.get("esperado"),
                             req.get("estado"), bool(req.get("reset")))
        except Exception as e:
            resp = {"fala": "", "ops": [], "bruto_op": "", "bruto_cv": "",
                    "erro": str(e)}
        print(json.dumps(resp, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
