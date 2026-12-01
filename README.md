<div align="center">
    <img src="assets/images/Logo.png" width="250" alt="Logo Universidad de La Salle">
</div>

# Triage Automático de PQRs por Nivel de Urgencia en el Sector Energético con Aprendizaje Profundo a partir de un Dataset Sintético — *Plataforma de Triaje*

> 🌐 **Aplicación en producción:** https://thesis-triage.onrender.com

## 📋 Información General

<div align="center">
    <img src="assets/images/author/Andy Rubiano.png" width="200" alt="Foto de Andrés Giovanny Rubiano Muñoz" style="border-radius: 10px;">
</div>

| Aspecto | Detalles |
|--------|----------|
| **Autor** | Andrés Giovanny Rubiano Muñoz "Andy Rubiano" |
| **Correo** | arubiano67@unisalle.edu.co |
| **Tutor** | Paola Andrea Zambrano Garcia |
| **Programa** | Maestría en Inteligencia Artificial |
| **Universidad** | Universidad de La Salle |
| **Líneas de Investigación** | Procesamiento del Lenguaje Natural (NLP) y Aprendizaje Profundo (Deep Learning) |
| **Año** | 2026 |
| **Estado** | En desarrollo |

> Este repositorio contiene la **plataforma web de triaje manual** del proyecto de grado: una aplicación Gradio, desplegada como servicio web en **Render**, donde los anotadores humanos clasifican el lote de simulación del objetivo 4. Es el tercer componente de la tesis, junto a **Thesis-Document** (documento en LaTeX) y **Thesis-Project** (código del pipeline y cuaderno de Colab).

---

## 🎯 Descripción del Proyecto

La validación en **entorno operativo simulado** (objetivo 4) mide cuánto tiempo ahorra el modelo seleccionado frente al triaje manual sobre un lote inédito de PQRs. Para ello hace falta una **referencia humana**: personas que clasifiquen el mismo lote, a ciegas y cronometradas. Esta plataforma reemplaza, para la web, la aplicación de escritorio en Tkinter del proyecto ([`3-manual_triage.py`](https://github.com/RubianoAndy/Thesis-Project/blob/main/src/simulation/3-manual_triage.py)), conservando **la misma lógica** y añadiendo lo necesario para que varios anotadores participen desde cualquier dispositivo y los resultados lleguen solos al cuaderno de Colab.

### Qué hace

- Presenta cada PQR **a ciegas** (sin la predicción del modelo, la etiqueta de oro, la categoría ni el subconjunto) y **en orden de llegada** (FIFO).
- **Cronometra** cada decisión desde que la PQR queda visible hasta que el anotador elige Alta, Media o Baja.
- Es **multi-anotador** (un archivo por persona) y **reanudable** desde cualquier dispositivo con el mismo identificador.
- Recoge la aceptación del **consentimiento informado** antes de empezar, con el mismo contenido del formato del apéndice de la tesis.
- Al terminar el lote aplica el **cuestionario de uso y apropiación de la interfaz** de la metodología (sección 6.6.4): la Escala de Usabilidad del Sistema (SUS, 10 afirmaciones), 9 ítems adaptados de TAM (utilidad percibida, facilidad de uso percibida e intención de uso) y 2 preguntas abiertas, antes de que el anotador conozca cualquier resultado.
- Sincroniza los resultados con el **repositorio de datos privado** de Hugging Face que consume el cuaderno de Colab.

### Flujo de datos

```
Cuaderno de Colab (Thesis-Project)            Hugging Face (dataset privado)            Render (esta app)        Anotadores
──────────────────────────────────            ──────────────────────────────            ─────────────────        ──────────
5.1 genera simulation.csv  ──publica──▶  <usuario>/thesis-simulation
                                           ├── simulation.csv  ────────lee────────▶  Thesis-Triage  ◀────────  clasifican
                                           ├── manual/<anotador>.csv  ◀──sincroniza cada minuto──┘
5.4 recupera manual/*.csv  ◀──descarga──   ├── consent/<anotador>.json
5.5 comparativa de tiempos · 5.6 análisis  └── questionnaire/<anotador>.json  (cuestionario SUS + TAM + abiertas)
    de errores · uso y apropiación
```

> ℹ️ La aplicación se aloja en Render y no en un *Space* de Hugging Face porque, desde 2026, los Spaces con Gradio requieren un plan de pago; los datasets de Hugging Face siguen siendo gratuitos y son donde viven los datos.

---

## 📁 Estructura del Repositorio

```
.
├── app.py               # Aplicación Gradio: pantallas de bienvenida, triaje, cuestionario y resumen; persistencia y sincronización
├── requirements.txt     # Dependencias (gradio, huggingface_hub)
├── render.yaml          # Blueprint de Render: servicio web gratuito, comandos y variables de entorno
├── .python-version      # Versión de Python que usa Render (3.12.10, la misma del proyecto)
├── README.md            # Este archivo
├── assets/
│   └── images/          # Logo institucional y foto del autor
├── docs/                # Capturas de las cuatro pantallas en escritorio (se muestran en este README)
│   └── mobile/          # Las mismas cuatro pantallas en un teléfono (390 px de ancho)
└── data/                # ⛔ se crea en ejecución y no se versiona: carpeta local sincronizada con el dataset
    ├── manual/          #    <anotador>.csv  → id, orden_llegada, etiqueta_humana, segundos
    ├── consent/         #    <anotador>.json → constancia de aceptación del consentimiento
    └── questionnaire/   #    <anotador>.json → respuestas del cuestionario (SUS, apropiación, abiertas) y puntajes
```

---

## 🖥️ Pantallas de la Plataforma

| Pantalla | Qué muestra | Equivalente en la versión de escritorio |
|---|---|---|
| **1. Bienvenida** | Consentimiento informado, casilla de aceptación, identificador del anotador y guía de los tres niveles de urgencia | `_showWelcome` |
| **2. Triaje** | Progreso (`PQR n de N`), tarjeta con asunto y mensaje, botones **Alta / Media / Baja**, **Saltar esta PQR** y **Guardar y salir** | `_showTriage` + `_decide` |
| **3. Cuestionario** | Al completar el lote: instrucciones y escala de 1 a 5, **Parte A** (10 afirmaciones del SUS), **Parte B** (9 ítems de apropiación agrupados por dimensión), **Parte C** (2 preguntas abiertas), botones **Enviar cuestionario** y **Responder más tarde** | — (nueva) |
| **4. Resumen** | Clasificados en la sesión, progreso acumulado, tiempo total y promedio por PQR, estado del cuestionario, botones **Continuar** / **Responder cuestionario** y **Salir** | `_showSummary` |

Atajos de teclado: **A** (Alta), **M** (Media), **B** (Baja), **S** (Saltar) y **Q** (Guardar y salir), activos solo cuando no se está escribiendo en un campo de texto. La interfaz usa siempre el tema claro, aunque el navegador del anotador esté en modo oscuro, y ocupa todo el ancho de la pantalla sin desbordes. Un indicador de pasos (1 · Consentimiento, 2 · Triaje, 3 · Cuestionario, 4 · Resumen) en la cabecera muestra en qué punto está el anotador.

**Cuestionario.** Aparece una sola vez por anotador, cuando las N PQRs del lote quedan clasificadas y antes del resumen, de modo que la valoración no se vea influida por ningún resultado. Las 19 afirmaciones (escala de Likert de 1 a 5) son obligatorias y las 2 preguntas abiertas son opcionales; si faltan afirmaciones, un aviso indica cuáles. Con **Responder más tarde** se pasa al resumen y el cuestionario queda pendiente: se vuelve a ofrecer al ingresar con el mismo identificador (botón **Responder cuestionario** del resumen). Los textos de los ítems son exactamente los de las tablas de la subsección 6.6.4 de la tesis.

**Identidad visual.** La plataforma sigue la identidad de la Universidad de La Salle: azul institucional (`#002E5B`) y dorado (`#F2A900`) sobre fondo claro, tipografía *Source Serif 4* para títulos e *Inter* para la lectura, y esquinas rectas en todos los elementos (sin bordes redondeados).

**Ajuste a la pantalla.** Cada pantalla ocupa exactamente el alto de la ventana, sin desplazamiento de página: solo se desplazan el texto del consentimiento, el cuerpo de la PQR y el formulario del cuestionario. En pantallas de alto medio (≤ 860 px, p. ej. portátiles de 1366 × 768) la bienvenida pasa a una versión compacta y, por debajo de 700 px, se vuelve al desplazamiento normal.

**Versión móvil.** En pantallas de hasta 760 px de ancho la plataforma se reorganiza en una sola columna con desplazamiento normal de la página: la cabecera se compacta, el consentimiento conserva su propio recuadro desplazable, la PQR se muestra completa con letra más pequeña y texto justificado, los botones **Alta / Media / Baja** se apilan a todo el ancho para tocarlos con el pulgar y el cuestionario muestra las cinco opciones debajo de cada afirmación.

<div align="center">
    <img src="docs/01-bienvenida.png" width="720" alt="Pantalla de bienvenida: consentimiento informado, identificador y guía de niveles"><br>
    <em>1 · Bienvenida</em><br><br>
    <img src="docs/02-triaje.png" width="720" alt="Pantalla de triaje: PQR a ciegas con botones Alta, Media y Baja"><br>
    <em>2 · Triaje</em><br><br>
    <img src="docs/03-cuestionario.png" width="720" alt="Pantalla del cuestionario de uso y apropiación: escala de 1 a 5, SUS, ítems de apropiación y preguntas abiertas"><br>
    <em>3 · Cuestionario</em><br><br>
    <img src="docs/04-resumen.png" width="720" alt="Pantalla de resumen: estadísticas de la sesión y estado del cuestionario"><br>
    <em>4 · Resumen</em>
</div>

<div align="center">
<table>
  <tr>
    <td align="center"><img src="docs/mobile/01-bienvenida.png" width="190" alt="Bienvenida en un teléfono"><br><em>1 · Bienvenida</em></td>
    <td align="center"><img src="docs/mobile/02-triaje.png" width="190" alt="Triaje en un teléfono"><br><em>2 · Triaje</em></td>
    <td align="center"><img src="docs/mobile/03-cuestionario.png" width="190" alt="Cuestionario en un teléfono"><br><em>3 · Cuestionario</em></td>
    <td align="center"><img src="docs/mobile/04-resumen.png" width="190" alt="Resumen en un teléfono"><br><em>4 · Resumen</em></td>
  </tr>
</table>
<em>Versión móvil (390 px de ancho)</em>
</div>

### Guía de clasificación mostrada al anotador

| Nivel | Criterio |
|---|---|
| 🔴 **Alta** | Riesgo a personas o infraestructura, corte total, emergencia que requiere atención inmediata. |
| 🟡 **Media** | Afectación parcial del servicio o inconformidad operativa que debe atenderse en el corto plazo. |
| 🟢 **Baja** | Consulta, trámite administrativo o solicitud sin afectación del servicio. |

---

## 🔒 Persistencia y Ética

- **Archivo por anotador:** cada decisión se agrega de inmediato a `data/manual/<anotador>.csv`; el identificador se normaliza a un *slug* seguro (sin tildes, minúsculas, guiones bajos), p. ej. `Andrés Rubiano` → `andres_rubiano.csv`.
- **Sincronización:** un `CommitScheduler` de `huggingface_hub` sube la carpeta `data/` al dataset privado **cada minuto**; al iniciar sesión se recupera el archivo del anotador si ya existe en el repositorio, lo que permite reanudar desde otro dispositivo o tras un reinicio del servicio.
- **Consentimiento informado:** no se puede comenzar sin aceptarlo; la aceptación queda en `data/consent/<anotador>.json` con fecha y hora. El texto reproduce el formato de consentimiento del apéndice de la tesis (objetivo del estudio, naturaleza sintética de las PQRs, datos que se registran, incluido el cuestionario, uso académico y seudonimizado, voluntariedad y retiro), en conformidad con la **Ley 1581 de 2012** de Protección de Datos Personales de Colombia.
- **Cuestionario:** las respuestas se guardan una sola vez en `data/questionnaire/<anotador>.json` bajo el mismo identificador de las decisiones, con fecha y hora, las 10 respuestas del SUS (claves `1`–`10`), las 9 del cuestionario de apropiación (claves `UP1`–`IU3`), las 2 abiertas (`mejoras`, `desconfianza`), el puntaje SUS de 0 a 100 (impares: respuesta − 1; pares: 5 − respuesta; suma × 2,5) y el promedio de cada dimensión. Al iniciar sesión se recupera del repositorio si ya existe, para no volver a pedirlo.
- **Cronómetro:** se mide en el servidor entre la presentación de la PQR y el clic de decisión; incluye la latencia de red de cada clic, despreciable frente a decisiones humanas de varios segundos.
- **Token en el servidor:** el token de escritura de Hugging Face solo existe como variable de entorno del servicio; nunca viaja al navegador del anotador.

---

## ⚙️ Requisitos

| Requisito | Versión / Detalle |
|-----------|-------------------|
| **Python** | 3.12.10 ([`.python-version`](.python-version)) |
| **Gradio** | 5.29.0 ([`requirements.txt`](requirements.txt)) |
| **huggingface_hub** | ≥ 0.30 ([`requirements.txt`](requirements.txt)) |
| **Alojamiento** | Render, servicio web del plan **Free** (512 MB de RAM; se duerme tras 15 min sin visitas y despierta en menos de un minuto) |
| **Dataset** | Repositorio de datos **privado** en Hugging Face con `simulation.csv` en la raíz (lo publica la sección 5.2 del cuaderno de Colab) |

### Variables de entorno del servicio

| Variable | Tipo | Valor |
|---|---|---|
| `HF_TOKEN` | secreto | Token de Hugging Face con permiso *write* |
| `DATASET_REPO` | valor | `<usuario>/thesis-simulation` |
| `PYTHON_VERSION` | valor | `3.12.10` (la fija [`render.yaml`](render.yaml)) |

---

## 🚀 Publicación en Render

1. **Dataset en Hugging Face:** crear el repositorio de datos `thesis-simulation` como **privado** y publicar `simulation.csv` (desde la celda 5.2 del cuaderno o subiéndolo a mano).
2. **Token en Hugging Face:** Settings → Access Tokens → *Create new token* de tipo **Write**.
3. **Cuenta en Render:** entrar a [render.com](https://render.com) con la cuenta de GitHub y autorizar el acceso al repositorio `Thesis-Triage`.
4. **Servicio:** *New → Blueprint*, elegir `Thesis-Triage`; Render lee [`render.yaml`](render.yaml) y pide el valor de `HF_TOKEN`. Confirmar con *Apply*. (Alternativa manual: *New → Web Service*, runtime Python, *Build Command* `pip install -r requirements.txt`, *Start Command* `python app.py`, plan Free, y las variables de la tabla anterior.)
5. **Arranque:** el primer despliegue tarda dos o tres minutos. En **Logs** debe aparecer `Running on local URL: http://0.0.0.0:10000`. Si aparece `Falta el secreto HF_TOKEN` o un error 404 de `simulation.csv`, revisar los pasos 2 y 1.
6. **Prueba:** abrir la URL `https://thesis-triage.onrender.com` (o la que asigne Render), aceptar el consentimiento, clasificar dos o tres PQRs con un identificador de prueba y verificar, un minuto después, que `manual/` y `consent/` aparecen en el dataset (y `questionnaire/` si se completa el lote y se envía el cuestionario). Borrar luego esos archivos de prueba.
7. **Anotadores:** compartir la URL; cada persona acepta el consentimiento, se identifica, clasifica y, al terminar el lote, responde el cuestionario. Puede cerrar y volver después con el mismo identificador. Si el servicio estaba dormido, la primera carga tarda hasta un minuto.

Cada `git push` a `main` vuelve a desplegar el servicio automáticamente.

### Ejecución local (opcional)

```bash
pip install -r requirements.txt
set HF_TOKEN=hf_...                      # Windows (PowerShell: $env:HF_TOKEN="hf_...")
set DATASET_REPO=<usuario>/thesis-simulation
python app.py
```

La aplicación queda en `http://localhost:7860`.

Para probar la interfaz **sin tocar el repositorio de datos** (p. ej. al ajustar el diseño), se puede indicar un lote local con `LOT_FILE`; en ese modo no se necesita `HF_TOKEN`, no se descarga nada y los archivos del anotador solo se escriben en `data/`, sin sincronizarse:

```bash
set LOT_FILE=ruta\a\simulation.csv          # PowerShell: $env:LOT_FILE="ruta\a\simulation.csv"
python app.py
```

---

## 🔗 Recursos

- [Thesis-Project — código del pipeline y cuaderno de Colab](https://github.com/RubianoAndy/Thesis-Project)
- [Gradio — documentación](https://www.gradio.app/docs)
- [huggingface_hub — `CommitScheduler`](https://huggingface.co/docs/huggingface_hub/guides/upload#scheduled-uploads)
- [Render — Blueprints (`render.yaml`)](https://render.com/docs/blueprint-spec)
- [Render — servicios web gratuitos](https://render.com/docs/free)

---

## 🔑 Palabras Clave

`Triaje Manual` · `Anotación Humana` · `Entorno Operativo Simulado` · `Gradio` · `Render` · `Hugging Face Datasets` · `Clasificación de PQRs` · `Priorización de Incidentes` · `Sector Energético` · `Consentimiento Informado` · `Usabilidad (SUS)` · `Apropiación (TAM)`

---

## 📧 Contacto

**Andrés Giovanny Rubiano Muñoz**
Maestría en Inteligencia Artificial · Universidad de La Salle
arubiano67@unisalle.edu.co

---

## 📄 Derechos Reservados

© 2026 Andrés Giovanny Rubiano Muñoz (Andy Rubiano). Todos los derechos reservados.

Este proyecto de grado y su contenido —investigación, código, plantillas, metodologías y documentación— son propiedad intelectual conjunta de:

- **Andrés Giovanny Rubiano Muñoz** (Andy Rubiano) — Autor
- **Universidad de La Salle** — Institución académica

El uso, reproducción o distribución requiere autorización previa escrita de los titulares de derechos.

---

<div align="center">
  Universidad de La Salle | Bogotá D. C., Colombia
</div>
