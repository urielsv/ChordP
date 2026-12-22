# Brief para el agente: detector de voicings de guitarra

> Este archivo es el punto de partida del repo. Leelo completo antes de hacer cualquier cosa.
> Copialo a la raíz del repo como `docs/BRIEF.md` y no lo borres: es la fuente de las decisiones iniciales.

## 0. Propósito: esto es para APRENDER

El objetivo principal del proyecto es que el dueño del repo **aprenda procesamiento digital de señales (DSP), análisis musical por computadora (MIR) y la física de la guitarra**. El detector funcionando es el objetivo secundario.

Consecuencias concretas para vos, agente:

1. **Cada feat incluye documentación de aprendizaje** (ver sección 5). Un feat sin su doc no está terminado.
2. **Las implementaciones propias son obligatorias** para todo el DSP central: STFT, CQT, detección de ataques, HPSS, suma armónica, NMF, estimación de f0 con inarmonicidad, modelo de afinación, digitación y Viterbi. No se reemplazan por llamadas a librosa ni a scipy de alto nivel (`scipy.signal.stft`, `librosa.cqt`, etc.). Sí se pueden usar `numpy.fft` y el álgebra lineal de numpy como primitivas.
3. **librosa es el oráculo** (comparación A/B), nunca una dependencia del núcleo. Ver sección 3.3.
4. **Se prefiere claridad sobre rendimiento.** Si una optimización oscurece la matemática, va en una función aparte, con la versión simple como referencia y un test que compare ambas.
5. Cuando haya una decisión de diseño con valor didáctico (por ejemplo, qué ventana usar), **explicá las alternativas** en la doc en lugar de elegir en silencio.

## 1. Qué construimos

Una herramienta que, a partir del audio de una guitarra, detecta:

1. Las notas exactas con su octava (por ejemplo `A2 E3 G#3 C#4`) y la desviación de afinación de cada una en cents.
2. El nombre del acorde, con inversión y extensiones (`Amaj7/E`, `Amaj9 (sin 5ta)`).
3. Las **3 digitaciones (cuerda, traste) más probables**, cada una con su probabilidad, dibujadas en un diapasón.
4. Un historial de los voicings usados.

Va acompañada de un **debugger web local** que muestra cada etapa del pipeline.

Alcance inicial: **guitarra limpia por DI, análisis offline de clips**. Micrófono, efectos y tiempo real llegan en la fase 6.

## 2. Pipeline conceptual

```
audio → preproceso → tiempo-frecuencia (STFT/CQT propias) → ataques → HPSS
      → estimación de varias notas simultáneas (suma armónica + cancelación, NMF)
      → f0 precisa + inarmonicidad + cents
      → nombre del acorde (teoría)
      → digitación: enumeración con restricciones + prior ergonómico + verosimilitud acústica
        (modelo de afinación por cuerda y traste)
      → Viterbi entre acordes; EM/Kalman para los parámetros de afinación
```

### 2.1 Modelo de afinación (referencia para las fases 4 y 5)

El error de afinación se modela **por cuerda y traste, no por grado del acorde**, porque las causas son físicas:

$$c_{obs} = 1200\log_2\frac{f}{f_{ET}} = \mu_g + \delta_s + \eta(s,k) + \varepsilon$$

- $\mu_g$: offset global. Se estima con la **media circular** de $\theta = 2\pi c/100$ (distribución von Mises).
- $\delta_s$: offset de la cuerda $s$. $\eta(s,k)$: entonación en el traste $k$ (compensación del puente, presión del dedo).
- $\varepsilon$: Student-t, con escala que sale de la incertidumbre de medición (cota de Cramér-Rao: $\mathrm{var}(\hat f)\propto 1/(\mathrm{SNR}\cdot N^3)$) más la de ejecución.
- f0 se obtiene ajustando $f_n = n f_0\sqrt{1+Bn^2}$ por mínimos cuadrados ponderados sobre todos los parciales.
- La verosimilitud de una digitación $F=\{(s_i,k_i)\}$ es el producto de esos términos por los de timbre.
- Las cuerdas asignadas son variables latentes, así que se aprende con **EM**. La deriva durante la sesión se sigue con un **Kalman por cuerda** (modelado como caminata aleatoria).

## 3. Stack

### 3.1 Núcleo
- **Python 3.12+**, dependencias con **uv**.
- **numpy** como única dependencia numérica del núcleo. **scipy** solo para primitivas puntuales (optimización, `scipy.special`), justificadas en el PR.
- **ruff** (lint y formato) y **pyright** en modo estricto sobre el paquete núcleo.
- **pytest** y **hypothesis** (tests de propiedades sobre señales sintéticas).
- **import-linter** con un contrato que prohíbe que el núcleo importe `librosa`, `dash` o `plotly`.

### 3.2 Debugger web local
- **Dash** (con Plotly). Callbacks para sincronizar zoom y cursor entre vistas, gráficos WebGL (`scattergl`, `heatmapgl` o equivalente actual) para espectrogramas grandes, y `html.Audio` para escuchar el clip y cada componente separado.
- **Vistas 3D** (requisito del dueño):
  - **Superficie o cascada (waterfall)** de tiempo × frecuencia × magnitud, para la STFT y la CQT. Hay que submuestrear para no matar el navegador.
  - **Hélice fasorial**: la señal multiplicada por $e^{-i2\pi f t}$, dibujada en (t, Re, Im), con un slider de frecuencia, para *ver* por qué la transformada "detecta" una frecuencia (el centro de masa se aleja del eje cuando la frecuencia coincide).
  - Opcional después: la señal analítica (Hilbert) en 3D.
- **kaleido** para exportar figuras estáticas (PNG/SVG) a `docs/figures/`.
- Antes de cerrar la elección, verificá en la doc oficial actual de Dash y Plotly que esto sigue siendo la forma recomendada. Si encontrás algo claramente mejor (por ejemplo Panel o HoloViews para vistas enlazadas), proponelo en un issue **antes** de cambiar.

### 3.3 A/B contra librosa
- librosa va en el grupo de dependencias `dev`/`debug`, nunca en el núcleo.
- Por cada implementación propia que tenga equivalente en librosa (STFT, CQT, onset strength, HPSS, chroma):
  - un adaptador en `reference/` que llama a librosa con parámetros equivalentes;
  - un **test de equivalencia** con tolerancia documentada (y la razón de la tolerancia: normalización, padding, tipo de ventana);
  - en el debugger, una **vista A/B**: propia | librosa | diferencia (en dB), más métricas (error máximo, error RMS, correlación).
- Si la diferencia no se puede reducir, se documenta **por qué** en la doc de aprendizaje. Eso también es aprendizaje.

### 3.4 Datos
- Sintéticos: Karplus-Strong con inarmonicidad, retardo entre cuerdas en el rasgueo y afinación desviada configurable. Con semilla fija y ground truth exacto.
- **GuitarSet** como ground truth real (pastilla hexafónica con anotaciones de cuerda y traste). Se descarga con un script; **no se commitea audio pesado**.
- Métricas con **mir_eval** (dependencia dev).

### 3.5 CI
GitHub Actions: `ruff check`, `ruff format --check`, `pyright`, `lint-imports`, `pytest`. Se corre en PRs y en pushes a `main`.

## 4. Flujo de trabajo

### 4.1 Skills (instalación con lock)
El agente principal es **Kiro CLI**. Las skills se instalan a nivel proyecto con el CLI de skills.sh, que escribe `.agents/skills/` y `skills-lock.json`. **Los dos se commitean.**

```bash
npx skills@latest add mattpocock/skills -a kiro-cli -p \
  -s setup-matt-pocock-skills grill-me grill-with-docs grilling triage \
     to-spec to-tickets implement tdd code-review pr diagnosing-bugs \
     research domain-modeling codebase-design prototype teach handoff \
     writing-for-agents wait-what
npx skills@latest add cathrynlavery/diagram-design -a kiro-cli -p
```

- Revisá los nombres con `npx skills@latest add mattpocock/skills -l` antes de instalar. Si alguno cambió, avisá.
- Para restaurar: `npx skills@latest install --frozen-lockfile`. Para actualizar: `npx skills@latest update -p`, con un commit propio `chore(skills): ...`.
- **No instales otras skills de comunidad sin preguntar primero al dueño**, con el link y la razón.
- En Kiro, las skills "user-invoked" de Matt (las que en otros agentes son `/grill-me`) se activan pidiéndolas por nombre.

### 4.2 Configuración inicial (`setup-matt-pocock-skills`)
Respuestas ya decididas:
- Issue tracker: **GitHub** (repo privado, con `gh`).
- Labels de triage: **los que trae la skill por defecto**.
- Ubicación de docs: glosario y ADRs donde la skill los pone por defecto. Las docs de aprendizaje van en `docs/learn/`.

### 4.3 Ciclo por feat
1. `grill-with-docs` (o `grill-me`) con el dueño para alinear el feat y el vocabulario.
2. `to-spec` → issue con la spec.
3. `to-tickets` → tickets tracer-bullet con sus dependencias (cuáles bloquean a cuáles).
4. `triage` para mover los issues por los estados.
5. Branch por ticket: `feat/<n-issue>-<slug>`, `fix/...`, `docs/...`.
6. `implement` (usa `tdd`: primero el test rojo).
7. Doc de aprendizaje y figuras (sección 5).
8. `code-review` → PR con la skill `pr`, que referencia el issue (`Closes #n`).
9. **No se hace merge sin aprobación del dueño. No se hace push directo a `main`.**

## 5. Documentación de aprendizaje (obligatoria por feat)

- Ubicación: `docs/learn/NN-slug.md` (NN es correlativo). Un índice en `docs/learn/README.md` con el orden de lectura recomendado.
- Idioma: **español**. El código, los identificadores y los commits van en **inglés**.
- Matemática en LaTeX de GitHub (`$...$` y `$$...$$`).
- Diagramas: skill **diagram-design** (HTML+SVG en `docs/diagrams/`, enlazados desde la doc). Cuando se pueda, **preferí las figuras reales del debugger** (`docs/figures/`).
- Toda figura se genera con un comando reproducible y con semilla fija, por ejemplo `uv run python -m debugger.export <figura>`. La doc incluye ese comando.

Plantilla:

```markdown
# NN. Título

## Qué problema resuelve en el proyecto
## Intuición (sin fórmulas)
## Matemática
   Definiciones, derivación de lo esencial, supuestos.
## Física / electrónica / computación
   Lo que aplique: cuerdas, ADC y muestreo, aliasing, precisión de float32,
   complejidad (por qué la FFT es O(N log N)), latencia, memoria.
## Cómo se traduce al código
   Links a archivo:línea. Correspondencia símbolo matemático → variable.
## Experimento reproducible
   Comando, figura, y qué observar en ella.
## A/B contra librosa (si aplica)
   Diferencias medidas y su causa.
## Errores comunes y límites
## Para profundizar
   Papers y libros (por ejemplo Müller, "Fundamentals of Music Processing";
   Klapuri 2006; Fitzgerald 2010; Brown 1991 para la CQT).
```

Cuando agregues un término nuevo, actualizá el glosario (la skill `domain-modeling` lo gestiona).

## 6. Estructura sugerida del repo

```
AGENTS.md
README.md
LICENSE                      # MIT
GLOSSARY.md                  # lo gestionan las skills de Matt
docs/
  BRIEF.md                   # este archivo
  adr/
  learn/
  diagrams/
  figures/
src/<paquete>/
  dsp/        stft, windows, cqt, onset, hpss, peaks, preprocess
  pitch/      salience (Klapuri), nmf, f0 (inarmonicidad)
  tuning/     modelo jerárquico, media circular, EM, Kalman
  theory/     nombres de acordes, intervalos, inversiones
  fretboard/  enumeración de digitaciones, costos, viterbi
  synth/      karplus_strong, chords, effects (para el banco de pruebas)
reference/    adaptadores librosa (solo dev)
debugger/     app Dash, vistas, export de figuras
scripts/      descarga de GuitarSet, etc.
tests/
```

El nombre `<paquete>` lo decide el dueño: preguntá antes de crear la estructura.

## 7. AGENTS.md (crealo en la fase 0)

Tiene que ser corto y apuntar a este brief. Debe contener como mínimo:

- **Propósito educativo** (resumen de la sección 0) y la regla de que cada feat lleva su doc en `docs/learn/`.
- **Conventional Commits obligatorios** (`feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci`, `build`), con scope opcional (`feat(dsp): own STFT with Hann window`). Validados con el hook `conventional-pre-commit` de pre-commit y en CI.
- Flujo de trabajo con issues, triage y PRs (sección 4.3). Sin push a `main` y sin merge sin aprobación.
- Regla del núcleo propio y librosa solo como oráculo (sección 3.3), reforzada por import-linter.
- Prohibido instalar skills de comunidad o dependencias nuevas sin avisar al dueño.
- Prohibido commitear audio pesado o datasets.
- Comandos: `uv sync`, `uv run pytest`, `uv run ruff check`, `uv run pyright`, `uv run lint-imports`, `uv run python -m debugger`.
- Definition of Done por feat: tests verdes, doc de aprendizaje, figura reproducible, glosario actualizado, PR que referencia el issue.

Usá la skill `writing-for-agents` para redactarlo.

## 8. Roadmap

Cada fase es un spec con sus tickets. No empieces una fase sin cerrar la anterior y sin pasar por `grill-me` con el dueño.

| Fase | Contenido | Criterio de aceptación | Docs de aprendizaje esperadas |
|---|---|---|---|
| **0. Bootstrap** | Repo, uv, herramientas, CI, pre-commit, skills con lock, `setup-matt-pocock-skills`, AGENTS.md, LICENSE MIT, estructura | CI verde con un test trivial; `skills-lock.json` commiteado | `00-como-usar-este-repo.md` |
| **1. Banco sintético y debugger base** | Karplus-Strong con inarmonicidad y rasgueo; STFT propia y ventanas; Dash con forma de onda, STFT A/B contra librosa, waterfall 3D y hélice fasorial | STFT propia ≈ librosa dentro de la tolerancia documentada; las vistas se sincronizan | Muestreo y aliasing; DFT/FFT y fasores; ventanas y fuga espectral; incertidumbre tiempo-frecuencia; física de la cuerda y Karplus-Strong |
| **2. CQT, ataques, HPSS, varias notas** | CQT propia (36 bins/octava) con A/B; flujo espectral con umbral adaptativo; HPSS; picos con interpolación parabólica y cents; suma armónica con cancelación iterativa | Recall/precisión por nota (mir_eval) sobre el banco sintético, reportados en el PR | CQT; detección de ataques; filtros de mediana y HPSS; series armónicas y ambigüedad de octava |
| **3. Calibración y NMF** | Sesión de calibración por (cuerda, traste); NMF con divergencia beta y penalización de dispersión; vista de activaciones | Mejora medida contra la fase 2 en el banco sintético y en GuitarSet | NMF y actualizaciones multiplicativas; divergencias; dispersión (sparsity) |
| **4. Teoría y digitación** | Nombre del acorde con inversiones y notas omitidas; enumeración de digitaciones con restricciones; costo ergonómico; f0 con inarmonicidad; verosimilitud con el modelo de afinación; top-3 con probabilidades en el diapasón | Top-1 y top-3 de digitación contra GuitarSet | Intervalos y conjuntos de clases de nota; inferencia bayesiana; Student-t y robustez; inarmonicidad y mínimos cuadrados; estadística circular |
| **5. Contexto temporal y aprendizaje** | Viterbi entre acordes; EM para δ_s y η; Kalman para la deriva | Mejora del top-1 contra la fase 4 | HMM y Viterbi; EM; filtro de Kalman |
| **6. Mundo real** | Micrófono (sin voice processing), blanqueo espectral, efectos sintéticos (distorsión/intermodulación, chorus, reverb, compresión), tiempo real causal | Degradación medida por efecto; latencia medida | Respuesta de micrófonos; intermodulación; procesamiento causal y buffers en tiempo real |

## 9. Primera sesión del agente

1. Leer este brief y confirmar con el dueño: nombre del paquete y URL del repo privado.
2. Verificar `gh auth status` y que el repo remoto es el correcto. **Si no coincide con lo esperado, detenerse y preguntar.**
3. Instalar las skills (sección 4.1) y correr `setup-matt-pocock-skills` con las respuestas de la sección 4.2.
4. Correr `grill-me` sobre la fase 0 y después `to-spec` y `to-tickets`.
5. Implementar la fase 0 por tickets, en PRs.
