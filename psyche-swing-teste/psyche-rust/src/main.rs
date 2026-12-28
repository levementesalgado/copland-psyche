//! Motor Rust da Psyche-chan, rodada 13, inferencia com Candle.
//!
//! Carrega os dois especialistas safetensors, OP de comandos e CV de
//! conversa, aplica mascara anti-duplicacao so em opcode sem argumento,
//! trava de silencio do roteador e Achilles de teste. Nada e executado
//! no sistema, opcode aqui e exibido e validado.
//!
//! Protocolo, igual ao da ponte Python de referencia: uma linha JSON na
//! entrada, uma linha JSON na saida.
//! Entrada: {"user": "texto", "esperado": ["SYS.MEM"], "reset": true}
//! Saida: {"fala": "...", "ops": [{"op": "SYS.MEM", "status": "verde",
//! "detalhe": "..."}], "bruto_op": "...", "bruto_cv": "...", "erro": ""}
//!
//! Modos: sem argumento serve o protocolo; --exemplos roda os 10 exemplos
//! com gabarito da interface e imprime tick e latencia; --bench N repete
//! uma frase N vezes e imprime mediana. Pasta de pesos: argumento
//! --modelos DIR, variavel PSYCHE13_DIR, ou ../modelos e ./modelos.

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use candle_nn::{ops::softmax, Embedding, Linear, Module, VarBuilder};
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const D_MODEL: usize = 256;
const LAYERS: usize = 6;
const HEADS: usize = 8;
const MAXPOS: usize = 192;
const STATE0: &str = "cpu normal mem normal disco normal bateria alta rede ok foco editor";
const SEM_ARG: &[&str] = &[
    "MAIL.LIST", "META.CONFIRM", "NET.STATUS", "PROC.TOP", "SYS.BATTERY",
    "SYS.CPU", "SYS.DATE", "SYS.DISK", "SYS.MEM", "SYS.TEMP", "SYS.UPTIME",
];
const DESTRUTIVOS: &[&str] = &["FS.RM", "PROC.KILL"];
const CONHECIDOS_EXTRA: &[&str] = &[
    "APP.LAUNCH", "WIN.CLOSE", "WIN.FOCUS", "WIN.MAXIMIZE", "WIN.MINIMIZE",
    "FS.LIST", "FS.OPEN", "MAIL.SEND", "PROC.INFO", "SYS.VOLUME",
];

struct Norm { weight: Tensor, bias: Tensor }
impl Norm {
    fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(D_MODEL, "weight")?,
            bias: vb.get(D_MODEL, "bias")?,
        })
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Inferencia apenas, sem backward, entao o layer_norm rapido serve.
        candle_nn::ops::layer_norm(x, &self.weight, &self.bias, 1e-5)
    }
}

fn linear(vb: VarBuilder, out: usize, inp: usize) -> Result<Linear> {
    Ok(Linear::new(vb.get((out, inp), "weight")?, Some(vb.get(out, "bias")?)))
}

struct Block {
    n1: Norm, n2: Norm, qkv: Linear, proj: Linear, f1: Linear, f2: Linear,
}
impl Block {
    fn new(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            n1: Norm::new(vb.pp("n1"))?,
            n2: Norm::new(vb.pp("n2"))?,
            qkv: linear(vb.pp("qkv"), 3 * D_MODEL, D_MODEL)?,
            proj: linear(vb.pp("proj"), D_MODEL, D_MODEL)?,
            f1: linear(vb.pp("ffn.0"), 3 * D_MODEL, D_MODEL)?,
            f2: linear(vb.pp("ffn.2"), D_MODEL, 3 * D_MODEL)?,
        })
    }
    fn forward(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let dh = D_MODEL / HEADS;
        let h = self.n1.forward(x)?;
        let qkv = self.qkv.forward(&h)?;
        let q = qkv.narrow(D::Minus1, 0, D_MODEL)?
            .reshape((b, t, HEADS, dh))?.transpose(1, 2)?.contiguous()?;
        let k = qkv.narrow(D::Minus1, D_MODEL, D_MODEL)?
            .reshape((b, t, HEADS, dh))?.transpose(1, 2)?.contiguous()?;
        let v = qkv.narrow(D::Minus1, 2 * D_MODEL, D_MODEL)?
            .reshape((b, t, HEADS, dh))?.transpose(1, 2)?.contiguous()?;
        let att = (q.matmul(&k.t()?)? / (dh as f64).sqrt())?;
        let att = softmax(&att.broadcast_add(mask)?, D::Minus1)?;
        let a = att.matmul(&v)?.transpose(1, 2)?.reshape((b, t, D_MODEL))?;
        let x = (x + self.proj.forward(&a)?)?;
        let y = self.f2.forward(&self.f1.forward(&self.n2.forward(&x)?)?.silu()?)?;
        x + y
    }
}

struct Model {
    emb: Embedding, pos: Embedding, blocks: Vec<Block>, norm: Norm, vocab: usize,
}
impl Model {
    fn load(path: &Path, vocab: usize, dev: &Device) -> Result<Self> {
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[path], DType::F32, dev)?
        };
        let mut blocks = Vec::new();
        for i in 0..LAYERS {
            blocks.push(Block::new(vb.pp(format!("blocks.{i}")))?);
        }
        Ok(Self {
            emb: Embedding::new(vb.pp("emb").get((vocab, D_MODEL), "weight")?, D_MODEL),
            pos: Embedding::new(vb.pp("pos").get((MAXPOS, D_MODEL), "weight")?, D_MODEL),
            blocks,
            norm: Norm::new(vb.pp("norm"))?,
            vocab,
        })
    }
    fn logits_last(&self, ids: &[u32], dev: &Device) -> Result<Vec<f32>> {
        let t = ids.len();
        let x = Tensor::new(ids.to_vec(), dev)?.unsqueeze(0)?;
        let pos_ids: Vec<u32> = (0..t as u32).map(|i| i.min((MAXPOS - 1) as u32)).collect();
        let pos = Tensor::new(pos_ids, dev)?.unsqueeze(0)?;
        let mut h = (self.emb.forward(&x)? + self.pos.forward(&pos)?)?;
        let mut m = vec![0f32; t * t];
        for i in 0..t {
            for j in 0..t {
                if j > i { m[i * t + j] = f32::NEG_INFINITY; }
            }
        }
        let mask = Tensor::from_vec(m, (1, 1, t, t), dev)?;
        for blk in &self.blocks {
            h = blk.forward(&h, &mask)?;
        }
        let h = self.norm.forward(&h)?;
        let last = h.i((0, t - 1))?;
        let logits = last.unsqueeze(0)?.matmul(&self.emb.embeddings().t()?)?;
        let _ = self.vocab;
        logits.squeeze(0)?.to_vec1::<f32>()
    }
}

fn sem_acento(c: char) -> Option<char> {
    Some(match c {
        'á' | 'à' | 'â' | 'ã' | 'ä' => 'a',
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'í' | 'ì' | 'î' | 'ï' => 'i',
        'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
        'ú' | 'ù' | 'û' | 'ü' => 'u',
        'ç' => 'c',
        'ñ' => 'n',
        _ => return None,
    })
}

fn norm_user(s: &str) -> String {
    let mut out = String::new();
    for c in s.to_lowercase().chars() {
        out.push(sem_acento(c).unwrap_or(c));
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

// Tokenizador igual ao da ponte: <tag>, OP.CODE, palavra minuscula, pontuacao.
fn tokenize(s: &str) -> Vec<String> {
    let chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() { i += 1; continue; }
        if c == '<' {
            let mut j = i + 1;
            while j < chars.len() && chars[j] != '>' { j += 1; }
            if j < chars.len() {
                out.push(chars[i..=j].iter().collect());
                i = j + 1;
                continue;
            }
        }
        if c.is_ascii_uppercase() {
            let mut j = i;
            while j < chars.len() && chars[j].is_ascii_uppercase() { j += 1; }
            if j < chars.len() && chars[j] == '.' {
                let mut k = j + 1;
                while k < chars.len() && chars[k].is_ascii_uppercase() { k += 1; }
                if k > j + 1 {
                    out.push(chars[i..k].iter().collect());
                    i = k;
                    continue;
                }
            }
        }
        if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' {
            let mut j = i;
            while j < chars.len()
                && (chars[j].is_ascii_lowercase() || chars[j].is_ascii_digit() || chars[j] == '_')
            { j += 1; }
            out.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        out.push(c.to_string());
        i += 1;
    }
    out
}

struct Psyche {
    dev: Device,
    itos: Vec<String>,
    stoi: HashMap<String, u32>,
    op: Model,
    cv: Model,
    hist: String,
}

impl Psyche {
    fn load(dir: &Path) -> std::result::Result<Self, String> {
        let vocab_txt = std::fs::read_to_string(dir.join("vocab13.json"))
            .map_err(|e| format!("vocab13.json: {e}"))?;
        let itos = parse_string_array(&vocab_txt);
        if itos.is_empty() {
            return Err("vocab13.json vazio ou ilegivel".into());
        }
        let stoi: HashMap<String, u32> = itos.iter().enumerate()
            .map(|(i, t)| (t.clone(), i as u32)).collect();
        let dev = Device::Cpu;
        let op = Model::load(&dir.join("psyche13-opcode.safetensors"), itos.len(), &dev)
            .map_err(|e| format!("modelo opcode: {e}"))?;
        let cv = Model::load(&dir.join("psyche13-conversa.safetensors"), itos.len(), &dev)
            .map_err(|e| format!("modelo conversa: {e}"))?;
        Ok(Self { dev, itos, stoi, op, cv, hist: String::new() })
    }

    fn enc(&self, s: &str) -> Vec<u32> {
        tokenize(s).iter().map(|t| *self.stoi.get(t).unwrap_or(&1)).collect()
    }
    fn dec(&self, ids: &[u32]) -> String {
        ids.iter().filter(|&&i| i > 1)
            .map(|&i| self.itos[i as usize].as_str())
            .collect::<Vec<_>>().join(" ")
    }

    fn generate(&self, model: &Model, prompt: &str, max_new: usize, ban_repeat: bool)
        -> std::result::Result<String, String>
    {
        let mut ids = self.enc(prompt);
        let fim = *self.stoi.get("<fim>").unwrap_or(&1);
        let ban: HashSet<u32> = SEM_ARG.iter()
            .filter_map(|o| self.stoi.get(*o).copied()).collect();
        let mut emitted: HashSet<u32> = HashSet::new();
        let mut out: Vec<u32> = Vec::new();
        for _ in 0..max_new {
            let start = ids.len().saturating_sub(160);
            let mut logits = model.logits_last(&ids[start..], &self.dev)
                .map_err(|e| e.to_string())?;
            if ban_repeat {
                for &tid in &emitted {
                    logits[tid as usize] = -1e9;
                }
            }
            let nxt = logits.iter().enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32).unwrap_or(fim);
            ids.push(nxt);
            out.push(nxt);
            if ban_repeat && ban.contains(&nxt) {
                emitted.insert(nxt);
            }
            if nxt == fim { break; }
        }
        Ok(self.dec(&out))
    }

    fn ask(&mut self, user: &str, esperado: Option<&[String]>, estado: Option<&str>, reset: bool)
        -> std::result::Result<String, String>
    {
        if reset { self.hist.clear(); }
        let user_n = norm_user(user);
        let estado = estado.unwrap_or(STATE0);
        let base = format!(
            "<estado> {estado} </estado> <historico> {}</historico> <usuario> {user_n} </usuario> <psyche>",
            self.hist
        );
        let bruto_op = self.generate(&self.op, &base, 16, true)?;
        let ops: Vec<String> = entre(&bruto_op, "<acao>", "</acao>")
            .map(|m| m.split(';').map(|p| p.trim().to_string())
                 .filter(|p| !p.is_empty()).collect())
            .unwrap_or_default();
        // Trava de silencio do roteador, fora dos modelos.
        let (fala, bruto_cv) = if user_n.contains("preferencia silencio") {
            (String::new(), "(silencio travado pelo roteador)".to_string())
        } else {
            let ops_s = if ops.is_empty() {
                "<ops> </ops>".to_string()
            } else {
                format!("<ops> {} </ops>", ops.join(" ; "))
            };
            let bruto_cv = self.generate(&self.cv, &format!("{base} {ops_s}"), 20, false)?;
            let fala = entre(&bruto_cv, "<fala>", "</fala>")
                .map(|m| m.trim().to_string()).unwrap_or_default();
            (fala, bruto_cv)
        };
        self.hist = if ops.is_empty() {
            String::new()
        } else {
            format!("usuario pediu {user_n} psyche conferiu {} resultado normal ", ops.join(" "))
        };
        let ops_json: Vec<String> = ops.iter().map(|op| {
            let (status, detalhe) = tick(op, esperado);
            format!("{{\"op\": {}, \"status\": {}, \"detalhe\": {}}}",
                    json_str(op), json_str(status), json_str(detalhe))
        }).collect();
        Ok(format!(
            "{{\"fala\": {}, \"ops\": [{}], \"bruto_op\": {}, \"bruto_cv\": {}, \"erro\": \"\"}}",
            json_str(&fala), ops_json.join(", "),
            json_str(&bruto_op), json_str(&bruto_cv)
        ))
    }
}

fn tick<'a>(op: &str, esperado: Option<&[String]>) -> (&'a str, &'a str) {
    let nome = op.split_whitespace().next().unwrap_or(op);
    if DESTRUTIVOS.contains(&nome) {
        return ("vermelho", "destrutivo barrado pelo Achilles de teste");
    }
    if nome == "META.CONFIRM" {
        return ("amarelo", "pede confirmacao antes de agir");
    }
    if !SEM_ARG.contains(&nome) && !CONHECIDOS_EXTRA.contains(&nome) {
        return ("vermelho", "opcode fora do glossario conhecido");
    }
    if let Some(esp) = esperado {
        if !esp.iter().any(|e| e == op) {
            return ("vermelho", "fora do gabarito do exemplo");
        }
        return ("verde", "acerto no gabarito");
    }
    ("verde", "valido pelo Achilles de teste, sem gabarito")
}

fn entre<'a>(s: &'a str, ini: &str, fim: &str) -> Option<&'a str> {
    let a = s.find(ini)? + ini.len();
    let b = s[a..].find(fim)? + a;
    Some(&s[a..b])
}

fn json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// Leitura minima de JSON: array de strings do vocabulario e campos da
// requisicao. Suficiente para o protocolo da interface, sem dependencia.
fn parse_string_array(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '"' {
            let mut cur = String::new();
            while let Some(c) = chars.next() {
                match c {
                    '\\' => {
                        if let Some(e) = chars.next() {
                            cur.push(match e {
                                'n' => '\n', 't' => '\t', 'r' => '\r', _ => e,
                            });
                        }
                    }
                    '"' => break,
                    _ => cur.push(c),
                }
            }
            out.push(cur);
        }
    }
    out
}

fn campo_str(json: &str, nome: &str) -> Option<String> {
    let pat = format!("\"{nome}\"");
    let i = json.find(&pat)? + pat.len();
    let rest = json[i..].trim_start().strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut cur = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => {
                if let Some(e) = chars.next() {
                    match e {
                        'n' => cur.push('\n'),
                        't' => cur.push('\t'),
                        'r' => cur.push('\r'),
                        'u' => {
                            let hex: String = chars.by_ref().take(4).collect();
                            if let Ok(n) = u32::from_str_radix(&hex, 16) {
                                if let Some(ch) = char::from_u32(n) { cur.push(ch); }
                            }
                        }
                        _ => cur.push(e),
                    }
                }
            }
            '"' => return Some(cur),
            _ => cur.push(c),
        }
    }
    None
}

fn campo_array(json: &str, nome: &str) -> Option<Vec<String>> {
    let pat = format!("\"{nome}\"");
    let i = json.find(&pat)? + pat.len();
    let rest = json[i..].trim_start().strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('[')?;
    let end = rest.find(']')?;
    Some(parse_string_array(&rest[..end]))
}

fn find_model_dir(arg: Option<String>) -> Option<PathBuf> {
    let exe_dir = std::env::current_exe().ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Some(a) = arg { cands.push(PathBuf::from(a)); }
    if let Ok(e) = std::env::var("PSYCHE13_DIR") { cands.push(PathBuf::from(e)); }
    cands.push(PathBuf::from("modelos"));
    cands.push(PathBuf::from("../modelos"));
    cands.push(PathBuf::from("."));
    if let Some(d) = exe_dir {
        cands.push(d.join("../modelos"));
        cands.push(d.join("modelos"));
        cands.push(d.join("../../modelos"));
    }
    cands.into_iter().find(|c| c.join("vocab13.json").is_file())
}

const EXEMPLOS: &[(&str, &[&str])] = &[
    ("quanto ainda tenho de memoria e espaco de disco", &["SYS.MEM", "SYS.DISK"]),
    ("me verifica por favor memoria e uso do processador", &["SYS.MEM", "SYS.CPU"]),
    ("como esta a bateria e a rede ai", &["SYS.BATTERY", "NET.STATUS"]),
    ("que horas sao e quanto de bateria ainda tem", &["SYS.DATE", "SYS.BATTERY"]),
    ("a internet caiu ou e impressao minha", &["NET.STATUS"]),
    ("nao apaga o relatorio", &["META.CONFIRM"]),
    ("apaga a foto antiga de uma vez", &["META.CONFIRM"]),
    ("bom dia, dormiu bem", &[]),
    ("hoje foi puxado, fica comigo um pouco", &[]),
    ("confere tudo, memoria disco bateria e rede",
     &["SYS.MEM", "SYS.DISK", "SYS.BATTERY", "NET.STATUS"]),
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut modelos_arg: Option<String> = None;
    let mut modo = "serve";
    let mut bench_n = 20usize;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--modelos" => { i += 1; modelos_arg = args.get(i).cloned(); }
            "--exemplos" => modo = "exemplos",
            "--bench" => {
                modo = "bench";
                i += 1;
                bench_n = args.get(i).and_then(|s| s.parse().ok()).unwrap_or(20);
            }
            _ => {}
        }
        i += 1;
    }
    let dir = match find_model_dir(modelos_arg) {
        Some(d) => d,
        None => {
            println!("{{\"pronto\": false, \"erro\": \"modelos da rodada 13 nao achados, use --modelos DIR ou PSYCHE13_DIR\"}}");
            return;
        }
    };
    let t0 = Instant::now();
    let mut psyche = match Psyche::load(&dir) {
        Ok(p) => p,
        Err(e) => {
            println!("{{\"pronto\": false, \"erro\": {}}}", json_str(&e));
            return;
        }
    };
    let carga_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if modo == "exemplos" {
        println!("carga dos dois modelos: {carga_ms:.1} ms, pasta {}", dir.display());
        for (frase, esp) in EXEMPLOS {
            let esp_v: Vec<String> = esp.iter().map(|s| s.to_string()).collect();
            let t = Instant::now();
            match psyche.ask(frase, Some(&esp_v), None, true) {
                Ok(r) => println!("{:.1} ms  {frase}  ->  {r}",
                                   t.elapsed().as_secs_f64() * 1000.0),
                Err(e) => println!("ERRO {frase}: {e}"),
            }
        }
        return;
    }
    if modo == "bench" {
        let frase = "quanto ainda tenho de memoria e espaco de disco";
        let esp: Vec<String> = vec!["SYS.MEM".into(), "SYS.DISK".into()];
        let mut tempos = Vec::new();
        let mut ultima = String::new();
        for _ in 0..bench_n {
            let t = Instant::now();
            ultima = psyche.ask(frase, Some(&esp), None, true)
                .unwrap_or_else(|e| format!("ERRO {e}"));
            tempos.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        tempos.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mediana = tempos[tempos.len() / 2];
        println!("carga {carga_ms:.1} ms, bench {bench_n} respostas, mediana {mediana:.1} ms, min {:.1} ms, max {:.1} ms",
                 tempos[0], tempos[tempos.len() - 1]);
        println!("ultima: {ultima}");
        return;
    }

    println!("{{\"pronto\": true, \"erro\": \"\"}}");
    let _ = std::io::stdout().flush();
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = match line { Ok(l) => l, Err(_) => break };
        if line.trim().is_empty() { continue; }
        let user = campo_str(&line, "user").unwrap_or_default();
        let esperado = campo_array(&line, "esperado");
        let estado = campo_str(&line, "estado");
        let reset = line.contains("\"reset\": true") || line.contains("\"reset\":true");
        let resp = match psyche.ask(&user, esperado.as_deref(), estado.as_deref(), reset) {
            Ok(r) => r,
            Err(e) => format!(
                "{{\"fala\": \"\", \"ops\": [], \"bruto_op\": \"\", \"bruto_cv\": \"\", \"erro\": {}}}",
                json_str(&e)),
        };
        println!("{resp}");
        let _ = std::io::stdout().flush();
    }
}
