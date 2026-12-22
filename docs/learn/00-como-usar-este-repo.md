# 00. Cómo usar este repo

## Qué problema resuelve en el proyecto

Antes de escribir la primera STFT hace falta un lugar donde cada cambio se verifique solo. Este repo tiene reglas que no dependen de la memoria de nadie: el núcleo no importa librosa, el núcleo está tipado de punta a punta, el formato es uno solo, y todo llega a `main` por un PR con CI verde. Esta doc explica qué herramienta vigila cada regla, por qué existe, y cómo es el ciclo de trabajo de cada feat.

## Intuición (sin fórmulas)

Pensalo como un banco de laboratorio. Antes de medir nada, calibrás los instrumentos y decidís qué cuenta como una medición válida. Las herramientas de este repo son esos instrumentos:

- **uv** asegura que tu máquina y CI usan exactamente las mismas versiones, gracias a `uv.lock`.
- **ruff** se ocupa del estilo y de errores comunes, así una revisión de código nunca discute comas.
- **pyright** comprueba los tipos. En el núcleo es estricto: cada función declara qué recibe y qué devuelve, lo que en DSP evita confundir un array de muestras con uno de bins.
- **import-linter** dibuja la frontera del núcleo: `chordp` no puede importar librosa, dash ni plotly.
- **pytest + hypothesis** prueban comportamiento. hypothesis genera cientos de señales al azar para buscar el caso que rompe una propiedad.
- **pre-commit** corre parte de esto antes de cada commit, para que te enteres en tu máquina y no en CI.

## Las herramientas, una por una

### uv: un entorno reproducible

`uv sync` crea `.venv/` con lo que dice `uv.lock`. En CI se usa `uv sync --locked`, que falla si `pyproject.toml` y `uv.lock` no coinciden: así nadie agrega una dependencia sin actualizar el lock. Python se fija en `.python-version` (3.13), y el paquete declara `>=3.12`.

Hay dos grupos de dependencias:

- **Runtime del núcleo:** solo numpy.
- **Grupo `dev`:** las herramientas de esta doc. En la fase 1 se suman librosa, dash y plotly en grupos de desarrollo, nunca en el runtime del núcleo.

### ruff: lint y formato

`ruff check` busca errores (imports sin usar, comparaciones raras, trampas de numpy con la regla `NPY`). `ruff format` reescribe el código con un formato único. Las reglas de docstrings (`D`) están apagadas a propósito: las explicaciones largas viven en estas docs, no en docstrings obligatorios.

### pyright: tipos estrictos en el núcleo

En `src/chordp` corre en modo **strict**: un parámetro sin tipo o un valor de tipo desconocido es un error. En `tests/`, `reference/` y `debugger/` corre en modo **standard**, porque los stubs de librosa y plotly están incompletos y el modo strict ahí sería pelear con ruido.

### import-linter: la frontera del núcleo

Este proyecto existe para que implementes vos cada algoritmo. Si `chordp` pudiera importar librosa, tarde o temprano una llamada a `librosa.cqt` reemplazaría la tuya sin que nadie lo note. El contrato `forbidden` lo impide de forma mecánica: analiza los imports del código fuente sin ejecutarlo, por eso funciona aunque librosa ni siquiera esté instalada.

librosa sí se usa, pero como **oráculo**: los adaptadores de `reference/` la llaman con parámetros equivalentes a los tuyos, y un test A/B compara los dos resultados con una tolerancia documentada.

Límite: un import dinámico (`importlib.import_module("librosa")`) no lo detecta ningún análisis estático. La regla de `AGENTS.md` cubre ese hueco.

### pytest + hypothesis: propiedades en vez de ejemplos

Un test de ejemplo dice "para esta entrada, esta salida". Un test de propiedad dice "para *cualquier* entrada válida, esto se cumple". El test de propiedades del repo dice:

$$\left|\mathrm{IFFT}(\mathrm{FFT}(x))_n - x_n\right| \le 10^{-12} \quad \text{para toda señal real } x \text{ de 1 a 256 muestras en } [-1, 1]$$

No es una igualdad exacta: en float64 la ida y vuelta deja errores de redondeo del orden de $10^{-16}$. El experimento 4 muestra qué pasa si se exige igualdad.

hypothesis genera las señales y, si una falla, la achica hasta el caso mínimo que sigue fallando (*shrinking*). Hay dos perfiles:

- **`dev`** (por defecto): aleatorio, y guarda en `.hypothesis/` los ejemplos que fallaron para volver a probarlos primero.
- **`ci`**: determinista (`derandomize=True`), sin base de datos, para que una corrida de CI se pueda repetir.

### pre-commit y Conventional Commits

`uv run pre-commit install` instala dos hooks:

- **`pre-commit`:** corre ruff sobre los archivos que vas a commitear y los arregla si puede. Si los modificó, el commit se frena para que revises y vuelvas a agregar.
- **`commit-msg`:** exige mensajes con formato [Conventional Commits](https://www.conventionalcommits.org/): `tipo(scope opcional): descripción`, con `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `chore`, `ci` o `build`.

Dentro de un PR se permiten commits `fixup!`. Al mergear se hace squash: el título del PR se vuelve el único commit en `main`, y por eso CI lo revisa en modo estricto.

### CI y la protección de `main`

Cada PR corre dos checks en GitHub Actions:

- **`checks`:** `uv sync --locked`, ruff, pyright, import-linter y pytest con el perfil `ci`.
- **`commits`:** el título del PR (estricto) y cada commit del PR (tolerante).

El ruleset `protect-main` exige un PR con los dos checks verdes, solo admite squash, y bloquea el force push y el borrado de `main`. Nadie tiene excepción, ni el dueño: los agentes usan tu token de `gh`, así que una excepción tuya también sería suya.

## El ciclo de un feat

Cada fase del roadmap (`docs/BRIEF.md` §8) se trabaja así, con las skills instaladas en `.agents/skills/`. En Kiro una skill se activa pidiéndola por nombre ("corré grill-me sobre la fase 1").

1. **`grill-me`** (o `grill-with-docs`): el agente te hace preguntas por rondas hasta que no queden decisiones sin tomar.
2. **`to-spec`**: publica la spec de la fase como issue padre.
3. **`to-tickets`**: la divide en tickets verticales ("tracer bullets"), como sub-issues con sus dependencias.
4. **`implement`** por ticket, en su rama (`feat/<issue>-<slug>`): primero el test rojo (`tdd`), después el código.
5. **Doc de aprendizaje** en `docs/learn/`, con su figura reproducible.
6. **`code-review`** y PR con la skill **`pr`** (`Closes #n`).
7. **Tu aprobación** en la conversación. Recién ahí el agente mergea.

## Cómo leer las docs de aprendizaje

Cada doc sigue la misma plantilla: el problema que resuelve en el proyecto, la intuición sin fórmulas, la matemática, la física o la computación detrás, cómo se traduce al código (con links a archivo y línea), un experimento reproducible, la comparación con librosa, errores comunes y lecturas para profundizar. Leelas en el orden del [índice](README.md): cada una usa lo que explicaron las anteriores. Los términos están en [`GLOSSARY.md`](../../GLOSSARY.md).

## Cómo se traduce al código

| Regla | Dónde vive |
|---|---|
| Versiones fijas | [`uv.lock`](../../uv.lock), [`.python-version`](../../.python-version), dependencias en [`pyproject.toml:10`](../../pyproject.toml#L10) |
| Reglas de ruff | [`pyproject.toml:35`](../../pyproject.toml#L35) |
| pyright strict en el núcleo | [`pyproject.toml:46`](../../pyproject.toml#L46) |
| Frontera del núcleo | [`pyproject.toml:55`](../../pyproject.toml#L55) |
| Perfiles de hypothesis | [`tests/conftest.py:11`](../../tests/conftest.py#L11) |
| Hooks locales | [`.pre-commit-config.yaml`](../../.pre-commit-config.yaml) |
| Check `checks` | [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) |
| Check `commits` | [`.github/workflows/commits.yml`](../../.github/workflows/commits.yml) |
| Protección de `main` | [`.github/rulesets/main.json`](../../.github/rulesets/main.json) |

## Experimento reproducible

Comprobá que cada herramienta falla cuando debe. Cada paso crea un archivo de prueba y lo borra al final.

```bash
uv sync
uv run pre-commit install

# 1. La frontera del núcleo: el contrato pasa a BROKEN.
echo 'import librosa' > src/chordp/_prueba.py
uv run lint-imports
rm src/chordp/_prueba.py

# 2. Tipos estrictos: errores en el núcleo, ninguno en tests/.
printf 'def escalar(x, k):\n    return [v * k for v in x]\n' > src/chordp/_prueba.py
cp src/chordp/_prueba.py tests/_prueba.py
uv run pyright src/chordp/_prueba.py tests/_prueba.py
rm src/chordp/_prueba.py tests/_prueba.py

# 3. Conventional Commits: el hook rechaza el mensaje.
git commit --allow-empty -m "agregué cosas"

# 4. hypothesis encuentra un contraejemplo cuando se quita la tolerancia absoluta.
sed -i.bak 's/atol=1e-12/atol=0/' tests/test_smoke.py
uv run pytest tests/test_smoke.py -q
mv tests/test_smoke.py.bak tests/test_smoke.py
```

Qué observar:

1. `chordp is not allowed to import librosa`.
2. Siete errores (`reportMissingParameterType`, `reportUnknownParameterType`, `reportUnknownVariableType`), todos en el archivo de `src/chordp`, ninguno en `tests/`.
3. `[Bad commit message] >> agregué cosas`.
4. El test falla con una señal como `x=array([0., 1., 1., ...])` y `Max relative difference among violations: inf`. hypothesis la achicó hasta valores simples (*shrinking*). La causa es la muestra en `0.`: la ida y vuelta por la FFT devuelve algo del orden de $10^{-16}$ en su lugar, y frente a un valor exacto de cero cualquier error relativo es infinito. Por eso los tests numéricos necesitan una tolerancia **absoluta** además de la relativa. Esta idea vuelve en la fase 1, al comparar la STFT propia contra librosa.

## Errores comunes y límites

- **Olvidar `uv run pre-commit install`** en un clon nuevo: los hooks no corren y te enterás en CI.
- **Instalar los hooks desde un worktree**: los worktrees comparten `.git/hooks`, y el hook apunta al `.venv` del worktree donde lo instalaste. Si borrás ese worktree, los hooks dejan de andar en todos. Instalalos desde el clon principal (`~/Developer/ChordP`).
- **Cambiar `pyproject.toml` sin `uv lock`**: CI falla en `uv sync --locked`. Usá `uv add` y `uv remove`, que actualizan los dos archivos.
- **Un hook "falla" porque arregló archivos**: ruff los reescribió. Revisá el diff, `git add` y volvé a commitear.
- **Merge de `main` dentro de la rama**: el commit se acepta, pero preferí `git rebase origin/main` para un historial limpio.
- **El perfil `dev` de hypothesis no es reproducible**: si falla un test de propiedad localmente, el ejemplo queda en `.hypothesis/` y se vuelve a probar primero en la próxima corrida.

## Para profundizar

- [Documentación de uv](https://docs.astral.sh/uv/): proyectos, lockfile y grupos de dependencias.
- [Documentación de hypothesis](https://hypothesis.readthedocs.io/): estrategias, *shrinking* y perfiles.
- [import-linter](https://import-linter.readthedocs.io/): tipos de contratos.
- [Conventional Commits](https://www.conventionalcommits.org/).
- MacIver, D. R. et al. (2019). "Hypothesis: A new approach to property-based testing". *Journal of Open Source Software*, 4(43), 1891.
