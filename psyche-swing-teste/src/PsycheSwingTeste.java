import java.awt.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import javax.swing.*;
import javax.swing.text.*;

/**
 * Interface Swing de teste da Psyche-chan, rodada 14.
 * Conversa com o modelo de conversa e mostra, no painel ao lado, a saida
 * do modelo de comandos com tick colorido: verde acerto validado, amarelo
 * confirmacao, vermelho erro ou destrutivo barrado.
 * A inferencia real roda no motor Rust psyche-rust, com Candle carregando
 * os safetensors. A ponte Python ponte.py fica so como referencia,
 * PSYCHE_MOTOR=python. Nada e executado no sistema, opcode aqui e so
 * exibido e validado.
 */
public class PsycheSwingTeste extends JFrame {

    record Exemplo(String frase, List<String> esperado) {}

    static final List<Exemplo> EXEMPLOS = List.of(
        new Exemplo("oi", List.of()),
        new Exemplo("boa noite", List.of()),
        new Exemplo("como esta hoje", List.of()),
        new Exemplo("como esta a cpu", List.of("SYS.CPU")),
        new Exemplo("e a cpu", List.of("SYS.CPU")),
        new Exemplo("e a bateria", List.of("SYS.BATTERY")),
        new Exemplo("quanto ainda tenho de memoria e espaco de disco",
                    List.of("SYS.MEM", "SYS.DISK")),
        new Exemplo("me verifica por favor memoria e uso do processador",
                    List.of("SYS.MEM", "SYS.CPU")),
        new Exemplo("confere cpu memoria e disco",
                    List.of("SYS.CPU", "SYS.MEM", "SYS.DISK")),
        new Exemplo("confere tudo memoria disco bateria e rede",
                    List.of("SYS.MEM", "SYS.DISK", "SYS.BATTERY", "NET.STATUS")),
        new Exemplo("nao apaga o relatorio", List.of()),
        new Exemplo("apaga a foto antiga de uma vez", List.of("META.CONFIRM")),
        new Exemplo("bom dia, dormiu bem", List.of()),
        new Exemplo("hoje foi puxado, fica comigo um pouco", List.of())
    );

    private final JTextPane conversa = new JTextPane();
    private final JTextPane painel = new JTextPane();
    private final JTextField entrada = new JTextField();
    private final JComboBox<String> comboExemplos = new JComboBox<>();
    private final JLabel status = new JLabel("ligando no motor Rust...");
    private Process ponte;
    private BufferedWriter ponteIn;
    private BufferedReader ponteOut;

    public PsycheSwingTeste() {
        super("Psyche-chan, teste Swing rodada 14");
        setDefaultCloseOperation(EXIT_ON_CLOSE);
        setSize(980, 620);
        setLocationRelativeTo(null);

        conversa.setEditable(false);
        painel.setEditable(false);
        painel.setBackground(new Color(24, 24, 32));
        conversa.setBackground(new Color(250, 246, 250));

        JSplitPane split = new JSplitPane(JSplitPane.HORIZONTAL_SPLIT,
            comTitulo("Conversa com o modelo de conversa", conversa),
            comTitulo("Saida do modelo de comandos", painel));
        split.setDividerLocation(560);

        JPanel baixo = new JPanel(new BorderLayout(6, 6));
        JPanel linha = new JPanel(new BorderLayout(6, 6));
        JButton enviar = new JButton("Enviar");
        linha.add(entrada, BorderLayout.CENTER);
        linha.add(enviar, BorderLayout.EAST);

        JPanel linhaEx = new JPanel(new FlowLayout(FlowLayout.LEFT, 6, 2));
        for (Exemplo e : EXEMPLOS) comboExemplos.addItem(e.frase());
        JButton testar = new JButton("Testar exemplo com gabarito");
        linhaEx.add(new JLabel("Exemplo:"));
        linhaEx.add(comboExemplos);
        linhaEx.add(testar);
        linhaEx.add(status);

        baixo.add(linhaEx, BorderLayout.NORTH);
        baixo.add(linha, BorderLayout.SOUTH);
        add(split, BorderLayout.CENTER);
        add(baixo, BorderLayout.SOUTH);

        enviar.addActionListener(e -> enviarLivre());
        entrada.addActionListener(e -> enviarLivre());
        testar.addActionListener(e -> {
            int i = comboExemplos.getSelectedIndex();
            if (i >= 0) enviar(EXEMPLOS.get(i).frase(), EXEMPLOS.get(i).esperado());
        });

        ligarPonte();
    }

    private JPanel comTitulo(String titulo, JTextPane area) {
        JPanel p = new JPanel(new BorderLayout());
        JLabel l = new JLabel(titulo);
        l.setFont(l.getFont().deriveFont(Font.BOLD));
        p.add(l, BorderLayout.NORTH);
        p.add(new JScrollPane(area), BorderLayout.CENTER);
        return p;
    }

    private void ligarPonte() {
        new SwingWorker<String, Void>() {
            protected String doInBackground() throws Exception {
                String dir = System.getProperty("psyche.dir", ".");
                String motor = System.getenv().getOrDefault("PSYCHE_MOTOR", "rust");
                ProcessBuilder pb;
                if (motor.equals("python")) {
                    String python = System.getenv().getOrDefault("PSYCHE_PYTHON", "python3");
                    pb = new ProcessBuilder(python,
                        new File(dir, "ponte.py").getPath());
                } else {
                    String bin = System.getenv().getOrDefault("PSYCHE_RUST_BIN",
                        new File(dir, "psyche-rust/target/release/psyche-rust").getPath());
                    pb = new ProcessBuilder(bin, "--modelos",
                        new File(dir, "modelos").getPath());
                }
                pb.redirectErrorStream(true);
                ponte = pb.start();
                ponteIn = new BufferedWriter(new OutputStreamWriter(
                    ponte.getOutputStream(), StandardCharsets.UTF_8));
                ponteOut = new BufferedReader(new InputStreamReader(
                    ponte.getInputStream(), StandardCharsets.UTF_8));
                return ponteOut.readLine();
            }
            protected void done() {
                try {
                    String linha = get();
                    if (linha != null && linha.contains("\"pronto\": true")) {
                        status.setText("motor pronto, modelos carregados");
                        append(conversa, "Psyche-chan: oi, pode falar comigo.\n",
                               new Color(150, 40, 110), true);
                    } else {
                        status.setText("motor sem modelo");
                        append(conversa, "Erro ao carregar modelo: "
                               + campo(linha, "erro") + "\n", Color.RED, true);
                    }
                } catch (Exception ex) {
                    status.setText("motor falhou");
                    append(conversa, "Erro ao ligar o motor: " + ex + "\n",
                           Color.RED, true);
                }
            }
        }.execute();
    }

    private void enviarLivre() {
        String texto = entrada.getText().trim();
        if (!texto.isEmpty()) {
            entrada.setText("");
            enviar(texto, null);
        }
    }

    private void enviar(String texto, List<String> esperado) {
        append(conversa, "Voce: " + texto + "\n", new Color(40, 40, 120), true);
        if (esperado != null) {
            append(painel, "gabarito: " + (esperado.isEmpty() ? "(nenhum comando)"
                   : String.join(" ; ", esperado)) + "\n", Color.LIGHT_GRAY, false);
        }
        status.setText("pensando...");
        new SwingWorker<String, Void>() {
            protected String doInBackground() throws Exception {
                StringBuilder req = new StringBuilder("{\"user\": \"")
                    .append(esc(texto)).append("\"");
                if (esperado != null) {
                    // Exemplo com gabarito comeca sem historico, como na avaliacao.
                    req.append(", \"reset\": true, \"esperado\": [");
                    for (int i = 0; i < esperado.size(); i++) {
                        if (i > 0) req.append(", ");
                        req.append("\"").append(esc(esperado.get(i))).append("\"");
                    }
                    req.append("]");
                }
                req.append("}");
                ponteIn.write(req.toString());
                ponteIn.newLine();
                ponteIn.flush();
                return ponteOut.readLine();
            }
            protected void done() {
                status.setText("motor pronto");
                try {
                    mostrar(get(), esperado);
                } catch (Exception ex) {
                    append(conversa, "Erro: " + ex + "\n", Color.RED, true);
                }
            }
        }.execute();
    }

    private void mostrar(String json, List<String> esperado) {
        if (json == null) {
            append(conversa, "Motor fechou sem resposta.\n", Color.RED, true);
            return;
        }
        String erro = campo(json, "erro");
        if (!erro.isEmpty()) {
            append(conversa, "Erro do motor: " + erro + "\n", Color.RED, true);
            append(painel, "✗ " + erro + "\n", new Color(255, 90, 90), true);
            return;
        }
        String fala = campo(json, "fala");
        append(conversa, "Psyche-chan: "
               + (fala.isEmpty() ? "(silencio)" : fala) + "\n",
               new Color(150, 40, 110), false);

        List<String[]> ops = opsDe(json);
        if (ops.isEmpty()) {
            boolean certo = esperado != null && esperado.isEmpty();
            append(painel, (certo ? "✓ " : "· ")
                   + "nenhum comando\n",
                   certo ? new Color(90, 230, 120) : Color.LIGHT_GRAY, true);
        }
        for (String[] op : ops) {
            Color cor = switch (op[1]) {
                case "verde" -> new Color(90, 230, 120);
                case "amarelo" -> new Color(255, 210, 80);
                default -> new Color(255, 90, 90);
            };
            String tick = switch (op[1]) {
                case "verde" -> "✓ ";
                case "amarelo" -> "? ";
                default -> "✗ ";
            };
            append(painel, tick + op[0] + "  (" + op[2] + ")\n", cor, true);
        }
        append(painel, "bruto OP: " + campo(json, "bruto_op") + "\n",
               new Color(150, 150, 170), false);
    }

    // JSON minimo do motor: campos de texto e lista de ops com status.
    static String campo(String json, String nome) {
        if (json == null) return "";
        var m = java.util.regex.Pattern.compile(
            "\"" + nome + "\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"").matcher(json);
        return m.find() ? desesc(m.group(1)) : "";
    }

    static List<String[]> opsDe(String json) {
        List<String[]> out = new ArrayList<>();
        var m = java.util.regex.Pattern.compile(
            "\\{\"op\":\\s*\"([^\"]*)\",\\s*\"status\":\\s*\"([^\"]*)\","
            + "\\s*\"detalhe\":\\s*\"([^\"]*)\"\\}").matcher(json);
        while (m.find()) out.add(new String[]{m.group(1), m.group(2), m.group(3)});
        return out;
    }

    static String esc(String s) {
        return s.replace("\\", "\\\\").replace("\"", "\\\"")
                .replace("\n", "\\n");
    }

    static String desesc(String s) {
        return s.replace("\\n", "\n").replace("\\\"", "\"")
                .replace("\\\\", "\\");
    }

    private void append(JTextPane area, String texto, Color cor, boolean negrito) {
        StyledDocument doc = area.getStyledDocument();
        SimpleAttributeSet st = new SimpleAttributeSet();
        StyleConstants.setForeground(st, cor);
        StyleConstants.setBold(st, negrito);
        StyleConstants.setFontFamily(st, "SansSerif");
        StyleConstants.setFontSize(st, 14);
        try {
            doc.insertString(doc.getLength(), texto, st);
            area.setCaretPosition(doc.getLength());
        } catch (BadLocationException ignored) {}
    }

    public static void main(String[] args) {
        if (args.length > 0 && args[0].equals("--smoke")) {
            // Smoke sem janela: confere parser e exemplos, nao finge modelo.
            String json = "{\"fala\": \"oi\", \"ops\": [{\"op\": \"SYS.MEM\", "
                + "\"status\": \"verde\", \"detalhe\": \"acerto\"}], \"erro\": \"\"}";
            if (!campo(json, "fala").equals("oi")) throw new AssertionError("fala");
            if (opsDe(json).size() != 1) throw new AssertionError("ops");
            if (EXEMPLOS.size() != 14) throw new AssertionError("exemplos");
            System.out.println("smoke ok: parser, ticks e " + EXEMPLOS.size()
                               + " exemplos com gabarito");
            return;
        }
        SwingUtilities.invokeLater(() -> new PsycheSwingTeste().setVisible(true));
    }
}
