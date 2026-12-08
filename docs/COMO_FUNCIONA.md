# De 27 km a 3 km: cómo nuestro modelo afina el clima de la Cordillera Blanca

El GFS es un pronóstico mundial: ve la sierra en cuadros de 27 km. El WRF es un modelo fino de 3 km que sí ve valles y nevados, pero es caro de correr. Nuestro código aprende a pasar del mapa grueso al fino. Mira los mapas reales de una hora que el modelo no vio en el entrenamiento, estación por estación.

WRF real: la respuesta correcta

[Las letras](#simbolos)[El reto](#reto)[El puntaje](#puntaje)[1 · Borrador](#borrador)[2 · Qué es P](#red)[3 · La U-Net](#unet)[4 · Cómo aprende](#aprende)[5 · Semillas](#semillas)[6 · Dos familias](#familias)[7 · Las 00 UTC](#cero)[8 · La mezcla](#mezcla)[9 · Corrección δ](#delta)[Resultado](#resultado)[Glosario](#glosario)

## Antes de empezar: ¿qué es P y qué significa cada letra?

La idea

**P es nuestra predicción.** Para cada hora entregamos 4 mapas de 70 × 35 píxeles: humedad, temperatura y los dos vientos. Esa pila de 4 mapas es Pt (la t dice de qué hora hablamos).

Si señalas un píxel p, Pt(p) es un solo número: lo que decimos que habrá ahí, por ejemplo “8.3 °C”. Todo el código existe para que P se parezca lo más posible al WRF.

Las fórmulas de esta página usan siempre las mismas letras. Un índice abajo dice *de qué hora o variable* hablamos: Pt es la predicción de la hora t. Un índice arriba entre paréntesis dice *qué modelo* la hizo: P(r,s) es la predicción de la receta r entrenada con la semilla s.

Cada idea difícil viene en tres partes: **la idea** (en palabras de todos los días), **la fórmula** (con cada pieza explicada) y **una animación** al lado.

Pt real de la hora de ejemplo (17 jun 2024, 13:00 en Lima): sus 4 capas. El cuadradito recorre el mapa y muestra, en ese píxel, lo que predijimos frente a lo que simuló el WRF.

**La predicción** de la hora t: los 4 mapas que entregamos. Pt(p) es su valor en el píxel p.

Una hora concreta, por ejemplo 17 jun 2024, 18 UTC.

Un píxel de 3 km: uno de los 70 × 35 = 2 450 del mapa.

Una de las 4 variables: humedad RH, temperatura T, viento U o viento V.

La hora del día, de 0 a 23 (en UTC).

El pronóstico grueso que entra: cuadros de 27 km.

El GFS estirado a 3 km. La flecha ↑ significa “subido de resolución”.

La respuesta correcta: el mapa fino que queremos imitar.

El sesgo: lo que el GFS↑ se equivoca siempre a la hora h.

El borrador: GFS↑ más el sesgo.

La red neuronal: recibe xt y devuelve una corrección para cada píxel.

Los pesos de la red: unos 2 millones de perillas que se ajustan solas al entrenar.

Todo lo que la red mira para la hora t: GFS, relieve, hora del día.

El tamaño típico de la corrección: sirve para cambiar de escala.

El error de entrenamiento: la “nota” que la red intenta bajar.

El largo de cada paso al ajustar las perillas θ.

La predicción de la receta r entrenada con la semilla s.

La predicción del miembro k de una mezcla, para la variable v.

El peso de un modelo dentro de una mezcla. Los pesos suman 1.

La corrección del sesgo reciente, y cuánto le creemos.

## El reto: un cuadro del GFS tapa valles enteros

La zona va de 115 m a 5 782 m de altura en menos de 100 km. Encima de ella caben apenas unos 40 cuadros del GFS (varios cortados por el borde), mientras que el WRF la describe con 70 × 35 = 2 450 píxeles de 3 km.

Para cada hora predecimos 4 mapas: humedad relativa **RH** (%), temperatura **T**, y viento **U** (oeste → este) y **V** (sur → norte) en m/s.

| Para aprender | 18 feb – 30 jun 2024: 2 935 horas con GFS y la respuesta WRF |
| --- | --- |
| Para predecir | 2 jul – 4 ago 2024: 792 horas, solo con GFS |
| Entregamos | 646 800 valores por variable: 264 horas (cada 3 h) × 2 450 píxeles |

Relieve real del WRF (más claro = más alto). Las líneas blancas son los bordes de los cuadros del GFS.

## Cómo nos califican

### El error típico: RMSE

La idea

El RMSE responde una pregunta: **¿de cuánto me equivoco normalmente?** Se toma el error de cada píxel y se eleva al cuadrado: así da igual si te pasas o te quedas corto, y un error de 2 °C pesa 4 veces más que uno de 1 °C. Luego se promedia y se saca la raíz para volver a °C.

La fórmula

- Pt(p,v)Nuestra predicción en el píxel p, a la hora t, para la variable v.
- WRFt(p,v)El valor real en ese mismo lugar y hora.
- ( … )²El error al cuadrado: el área de un cuadrado cuyo lado mide el error.
- Σ y 1/NSumar todos esos cuadrados (cada hora evaluada × 2 450 píxeles) y dividir entre cuántos son: un promedio.
- √La raíz devuelve el número a las unidades de la variable (%, °C, m/s).

Míralo: 8 píxeles reales de la fila del nevado más alto, temperatura, hora de ejemplo. Rojo: la predicción se pasa; azul: se queda corta.

### Juntar 4 variables en un solo puntaje

La idea

No se puede sumar 8 % de humedad con 0.8 °C: es como sumar metros con kilos. Por eso cada error se divide entre **S**, el error que tendría una predicción tonta (decir siempre el clima promedio). Así cada variable queda como “qué fracción del error tonto cometo”. El puntaje es 1 menos el promedio de esas 4 fracciones.

La fórmula

- SvEl error del clima promedio en la variable v: 25.36 % (RH), 2.07 °C (T), 2.68 m/s (U), 2.09 m/s (V).
- RMSE / S0 sería perfecto; 1, tan malo como decir el clima promedio.
- 1 − ¼ ΣPromedio de las 4 fracciones, dado vuelta: 1 es perfecto, 0 es igual al clima promedio y negativo es peor.

### Puntaje de cada etapa (validación 16–30 jun)

El GFS solo, estirado a 3 km, saca menos que cero: peor que el clima promedio. Cada etapa del código le suma.

## Paso 1 · Un borrador físico

Antes de cualquier red armamos un borrador **B** con dos ideas simples: estirar el GFS a 3 km y quitarle el error que comete siempre.

### Estirar: interpolación bilineal

La idea

Un píxel de 3 km cae entre 4 cuadros del GFS. Para darle un valor mezclamos los 4 como pinturas: el cuadro más cercano pone más pintura. El truco geométrico: el peso de cada esquina es el área del rectángulo del lado opuesto. Si el píxel está pegado a una esquina, el rectángulo opuesto es casi todo el cuadro y esa esquina manda.

La fórmula

- ckLos 4 centros de cuadros GFS que rodean al píxel (noroeste, noreste, suroeste, sureste).
- a, bDónde cae el píxel dentro del cuadro: a de oeste a este, b de norte a sur, de 0 a 1.
- ωkEl peso de cada esquina = el área del rectángulo opuesto. Los 4 suman 1 porque juntos llenan el cuadro.

Valores de ejemplo en las esquinas. Cada rectángulo tiene el color de la esquina a la que le da peso.

### Quitar el error de siempre: el sesgo

La idea

Si tu reloj se adelanta 13 minutos todos los días, no necesitas otro reloj: le restas 13. En el nevado más alto (5 782 m), el cuadro del GFS mezcla la cumbre con valles más bajos y tibios, así que a las 13:00 marca unos 13 °C de más casi todos los días. Ese error repetido es el **sesgo**. Lo medimos en cada píxel y para cada hora del día, y se lo quitamos.

La fórmula

- WRF − GFS↑Cuánto se equivocó el GFS estirado ese día, en ese píxel (cada punto de la animación).
- h, NhLa hora del día y cuántos días de entrenamiento tienen esa hora.
- sh(p)El promedio de esos errores: la línea roja, que se calma en −12.97 °C.
- BEl borrador: el GFS estirado más su error de siempre. Sube el puntaje de −0.13 a 0.317.

error de un día (WRF − GFS↑)promedio hasta ese día

### El sesgo de todos los píxeles a la vez

Repetir la misma cuenta en los 2 450 píxeles da un mapa del error de siempre. A las 13:00 el mapa de temperatura dibuja la cordillera: el GFS se pasa en las cumbres (azul, hay que restar) y se queda corto en los valles (rojo, hay que sumar).

Sesgo s a las 18 UTC (13:00 en Lima)

El relieve, para comparar

## Paso 2 · La red neuronal: cómo se arma P

### P = borrador + corrección

La idea

La red no dibuja el mapa desde cero. Recibe el borrador B y aprende solo lo que le falta: la parte del error que cambia de un día a otro (una brisa de valle, una nube de tarde). Mira el corte de la zona de oeste a este, pasando por la cumbre más alta: cada etapa acerca la curva a la del WRF.

La fórmula

- ytLo que la red debe aprender: lo que le falta al borrador para llegar al WRF.
- σEl tamaño típico de esa corrección, uno por variable. Dividir entre σ es como cambiar de moneda: la red ve números de tamaño parecido en humedad y en temperatura.
- fθ(xt)La red: mira xt y devuelve la corrección de cada píxel (en la moneda de σ).
- PtLa predicción: borrador más corrección, devuelta a sus unidades al multiplicar por σ.

GFS↑ (estirado)B (borrador)P (predicción)WRF real

### Qué mira la red (xt)

- El GFS de 5 horas seguidas, de t − 2 a t + 2: lo que viene y lo que pasó.
- El GFS del día: el de las 00 UTC y su promedio, o las 8 fotos del día cada 3 horas.
- La hora del día (24 opciones).
- 12 mapas de relieve: altura, pendientes, valles y crestas a varias escalas, orientación, curvatura.
- 8 mapas extra que la red inventa y aprende sola.
- Una pista física: el aire que el viento empuja ladera arriba (a la derecha).

La red no recibe reglas de meteorología: recibe estos mapas y descubre sola cómo combinarlos.

### Una pista física: el aire que sube la ladera

La idea

Si el viento sopla contra una montaña, el aire no puede atravesarla: sube. Al subir se enfría y puede formar nubes; al bajar por el otro lado se calienta y se seca. Esta cuenta le dice a la red cuánto aire está siendo empujado hacia arriba en cada píxel.

z = altura del terreno; ∂z/∂x = cuánto sube hacia el este; U, V = el viento. Si el viento va hacia donde el terreno sube, w↑ es positivo.

el aire sube (w↑ > 0)baja (w↑ \< 0)terreno plano

## Paso 3 · Por dentro de la red: la U-Net

fθ es una U-Net. Se llama así porque su dibujo tiene forma de U: baja la resolución, llega al fondo y vuelve a subir. Para entenderla bastan tres ideas: **lupas**, **alejar la cámara** y **atajos**.

### Idea 1 · La lupa: una convolución

La idea

Una convolución es una lupa de 3 × 3 píxeles que recorre todo el mapa. En cada lugar multiplica los 9 valores que ve por 9 números fijos (el **filtro**) y los suma: sale un número. Con el filtro de la animación, la lupa detecta dónde el terreno sube hacia el este.

La red no recibe filtros hechos: **aprende** sus 9 números. La primera capa de nuestra U-Net tiene 48 lupas distintas; cada una produce un mapa nuevo (un “canal”): una puede aprender a ver crestas, otra el aire húmedo, otra el contraste entre valle y cumbre.

La fórmula

- x(i, j)El mapa de entrada en la fila i, columna j.
- K(a, b)El filtro: 9 pesos (son parte de θ). a, b recorren los 9 vecinos.
- Σ ΣMultiplicar cada vecino por su peso y sumar: la lupa en un lugar.
- c, GELUUn ajuste fijo y un “filtro de ruido” que deja pasar lo positivo y aplasta lo negativo. Sin él, apilar lupas sería lo mismo que usar una sola.

Míralo: relieve real alrededor del nevado más alto (números en km). Rojo en el resultado = el terreno sube hacia el este; azul = baja.

### Ideas 2 y 3 · Alejar la cámara y volver con atajos

La idea: alejar la cámara

Una lupa 3 × 3 solo ve 9 km. Para saber si viene aire húmedo de la Amazonía o si estamos a sotavento de la cordillera hay que mirar más lejos. La U-Net resume cada 2 × 2 píxeles en uno (70×35 → 35×18 → 18×9): la misma lupa ahora cubre 4 veces más terreno. En el fondo de la U, cada número “ve” unos 53 píxeles a la redonda (≈ 160 km): más que el ancho de toda la zona.

La idea: los atajos

Al volver a subir, el mapa del fondo está borroso: sabe el *qué* (aire frío al este) pero no el *dónde exacto* (qué quebrada). El atajo trae el mapa fino que se guardó en la bajada y lo pone al lado; una lupa aprende a combinar los dos: contexto del fondo + bordes del atajo.

Las fórmulas

- ℓEl nivel de la U: 0 arriba (70×35), 1 al medio (35×18), 2 en el fondo (18×9).
- 2i + aLa misma lupa, pero saltando de 2 en 2: el mapa queda a la mitad de cada lado.
- agrandarInterpolación bilineal, la misma del Paso 1.
- \[ · , · \]Poner un mapa junto al otro (como hojas apiladas) para que la lupa vea los dos a la vez.

Ilustración con el mapa WRF de la hora de ejemplo, para que se vea. Dentro de la red pasa lo mismo con 48 a 96 mapas internos que la red inventa (los números de cada caja). En la red real el resumen 2 × 2 lo hace una lupa aprendida; aquí usamos el promedio.

## Paso 4 · Cómo aprende la red

### Bajar el error: descenso por gradiente

La idea

Imagina que bajas un cerro con niebla: no ves el fondo, pero sientes con el pie hacia dónde baja el suelo (la pendiente) y das un paso en esa dirección. Repites. Eso hace la red con sus 2 millones de perillas a la vez. **η** es el largo del paso: muy corto y tardas una eternidad; muy largo y te pasas al otro lado del valle.

Las fórmulas

- L(θ)La nota del examen de práctica: el RMSE de la red en un lote, promediado en las 4 variables. Es la altura del cerro.
- b, |b|El lote: 32 horas de entrenamiento sacadas al azar (de días distintos). |b| = 32.
- ∇LEl gradiente: la pendiente bajo tus pies, para cada perilla. Apunta cuesta arriba; por eso se resta.
- ηEl largo del paso (tasa de aprendizaje). Usamos AdamW, una versión más lista de este paso que adapta el largo para cada perilla.

Largo del paso η =

Error de juguete con una sola perilla, para que se vea. La línea roja es la pendiente bajo la bolita.

### El largo del paso cambia: OneCycle

La idea

Como salir a correr: primero calientas con pasos cortos, luego das trancos largos para recorrer terreno (explorar), y al final acortas el paso para frenar justo en el fondo del valle, sin pasarte.

La fórmula

- kEl número de ajuste: de 1 a 1 380 (15 épocas × 92 lotes).
- fkQué fracción de la fase ya se recorrió, de 0 a 1. Hay dos fases: subida (30 % de los ajustes) y bajada.
- ηini → ηfinSubida: de 0.00008 a 0.002. Bajada: de 0.002 a casi 0. El coseno hace que el cambio sea suave al empezar y al terminar.

### Una copia tranquila de la red: EMA

La idea

Las perillas tiemblan de un paso a otro, porque cada lote de 32 horas es distinto. La EMA guarda aparte un promedio de las últimas versiones de la red: como promediar muchas fotos movidas para sacar una nítida. Esa copia promedio es la que predice.

La fórmula

- θ̄La copia promedio (EMA = promedio móvil exponencial).
- 0.995jCuánto pesa la versión de hace j pasos: se olvida a la mitad en unos 140 pasos. En la práctica recuerda los últimos \~200.

θ: la perilla tras cada lote (tiembla)θ̄: la copia promedio (estable)

En la animación el factor es 0.95 (recuerda \~20 pasos) para que se vea; en la red es 0.995. La copia va un poco detrás, pero sin temblar.

### Lotes y épocas, en cámara rápida

aún no vista en esta épocaya vistaen la mano actual (32)

Cada cuadradito es una hora de entrenamiento: 2 935 en total, del 18 feb al 30 jun.

La idea

Imagina un mazo de 2 935 tarjetas, una por cada hora: por delante los mapas del GFS, por detrás la respuesta del WRF. La red baraja, saca una **mano de 32** (un lote), intenta responder, voltea las tarjetas y ajusta sus perillas un poquito (un paso de la bolita). Cuando ya pasó por todo el mazo (92 manos; la última trae 23 tarjetas) termina **una época**. Entonces vuelve a barajar y repite, hasta 15 épocas.

¿Por qué no una sola época? Cada ajuste es pequeño: con una pasada la red recién empieza a aprender. ¿Por qué no 100? Se aprendería las tarjetas de memoria (*sobreajuste*) y fallaría en días nuevos. Por eso siempre medimos con días que no vio (16–30 jun).

## Paso 5 · Qué es una semilla y por qué entrenamos varias

### La semilla fija el azar

La idea

Entrenar una red tiene azar: las perillas θ empiezan con valores al azar, el mazo se baraja distinto en cada época y el *dropout* apaga neuronas al azar. La **semilla** es el número que fija ese azar, como el número de una partida guardada: con la misma semilla sale exactamente la misma red; con otra, una red un poco distinta.

Cada red baja a un “valle” distinto del error: aciertan parecido, pero se equivocan en lugares diferentes.

### Promediar semillas: los errores se cancelan

La idea

Tres tiradores con pulso distinto: cada dardo falla un poco hacia un lado diferente. Si promedias dónde cayeron los tres, el promedio cae más cerca del centro. Pero si los tres fallan igual (por ejemplo, el viento los empuja a todos), promediar no arregla esa parte: esa es la ρ de la fórmula.

- P(s)La predicción de la red entrenada con la semilla s. Usamos S = 3 por receta.
- σ²Cuánto se dispersa el error de una red sola.
- ρQué tanto se parecen los errores de dos semillas (0 = nada, 1 = idénticos). La parte que no se parece se divide entre S.

Parecido entre los errores ρ =

Simulación. Dardos de colores: 3 semillas; × negra: su promedio. Mueve ρ: con ρ = 1 promediar no sirve de nada; con ρ = 0 el error baja a √(1/3) ≈ 0.58.

### Resultado real en validación

Dos de nuestras redes, cada una con 3 semillas. Una semilla sola saca \~0.481; el promedio de las 3, 0.490. Promediar suma casi un punto entero, sin cambiar nada más.

## Paso 6 · Dos familias de redes, entrenadas con todo el train

### Modelo del equipo: 0.50372 por sí solo

La idea

Cada **receta** es una forma distinta de armar la red; cada **semilla**, un intento distinto de esa receta. Primero promediamos los 3 intentos de cada receta y luego las 5 recetas: 15 redes, todas con el mismo voto (1/15).

- P(r,s)El mapa que predice la receta r entrenada con la semilla s.
- ⅓ ΣsPromedio de las 3 semillas de una receta.
- ⅕ ΣrPromedio de las 5 recetas.

| Receta | Qué la hace distinta |
| --- | --- |
| CNN | Sencilla, sin bajar de resolución; parte del clima promedio y no del GFS; 30 épocas |
| U-Net | Contexto amplio + detalle fino (Paso 3) |
| U-Net inicio | Además ve el GFS de las 00 UTC y el promedio del día hasta esa hora |
| U-Net día | Ve las 8 fotos del día; su error pesa cada variable como Kaggle |
| Transformer | Atención en ventanas de 7 × 7 píxeles (abajo) |

Cada caja de arriba es una red entrenada (receta × semilla). Las flechas son promedios.

### La receta Transformer: cada píxel consulta a sus vecinos

La idea

En una ventana de 7 × 7 píxeles, cada píxel “pregunta” a los otros 48: ¿quién se parece a mí? Y escucha más a los parecidos. Así, un píxel en una ladera puede aprender de otro a la misma altura en la ladera de enfrente, aunque no sea su vecino inmediato. La lupa de la convolución trata igual a todos los vecinos; la atención elige a quién escuchar según el caso.

- qi, kjLa “pregunta” del píxel i y la “etiqueta” del píxel j: dos listas de números que la red aprende.
- q · kQué tanto encaja la pregunta con la etiqueta: más encaje, más atención.
- aijCuánto escucha i a j. La fracción hace que todos los aij de i sumen 1.
- vjLo que j tiene para contar. La salida es un promedio de lo que cuentan los vecinos, pesado por la atención.

Ilustración sobre el relieve real: aquí el parecido se mide por la altura. La red aprende sus propias preguntas y etiquetas.

### PucpPandaPrime: un jurado con votos distintos por variable

La idea

7 U-Nets distintas (cada una con 3 semillas) y 2 regresiones lineales forman un jurado. Cada miembro vota con un peso distinto en cada variable, según qué tan bien la predijo del 16 al 30 de junio. Los pesos son positivos y suman 1: el resultado es siempre un promedio.

- kUn miembro del jurado (fila de la tabla).
- wk,vSu voto en la variable v (cada casilla). Las casillas vacías son 0: ese miembro no vota ahí.

Pesos reales en las horas que no son 00 UTC. A las 00 UTC el ridge 00 se lleva entre 0.6 y 0.8 (Paso 7).

### La regresión ridge: una recta con freno

La idea

El ridge es el modelo más simple: una suma pesada de las entradas, píxel por píxel. Su problema: dos cuadros GFS vecinos dicen casi lo mismo. Sin freno, la regresión puede darle +3 a uno y −2 al otro: se cancelan en los datos de entrenamiento, pero explotan en un día nuevo. El freno λ castiga los pesos grandes y la obliga a repartir: 0.5 y 0.5.

- βLos pesos de cada entrada (cuánto aporta cada cuadro GFS).
- (y − xᵀβ)²El error de la recta en cada hora de entrenamiento.
- λ‖β‖²El freno: suma de los pesos al cuadrado, multiplicada por λ. Más λ, pesos más chicos y más estables.

Es simple, rapidísima y se equivoca distinto que las redes: por eso suma en el jurado.

Freno λ = **10**

Simulación: cada segundo llega una muestra nueva de 25 días. Las rayitas grises son los pesos de las muestras anteriores: sin freno saltan; con freno casi no se mueven.

### Al final, cada hora se alisa con sus vecinas

La idea

El clima no da saltos bruscos de una hora a la siguiente, pero las predicciones a veces sí. Promediar cada hora con la anterior y la siguiente quita esos saltitos sin mover la tendencia. Los pesos 0.2 + 0.6 + 0.2 suman 1. Las 00 UTC no se tocan (Paso 7).

predicción originalalisadalas 3 horas que se promedian

## Paso 7 · Las 00 UTC van aparte

La idea

El WRF se “pone en hora” con el GFS todos los días a las 00 UTC (19:00 en Lima), como un reloj que se sincroniza. En ese momento los dos mapas se parecen mucho. Después, el WRF corre por su cuenta y desarrolla brisas de valle y nubes de tarde que el GFS no ve: el error crece durante el día.

A esa hora una regresión lineal con los cuadros GFS vecinos acierta más que las redes. Por eso a las 00 UTC mezclamos:

Redes Prime en validación (16–30 jun), con y sin el retoque de las 00 UTC.

GFS estiradoborrador B

Datos reales: error promedio de cada hora del día en el entrenamiento (18 feb – 15 jun), en unidades de S.

## Paso 8 · La mezcla final

### Por qué mezclar dos modelos que ya son buenos

La idea

Piensa en el error de cada modelo como una flecha: cuánto y hacia dónde se equivoca (en todos los píxeles a la vez). El error de la mezcla es la flecha promedio. Si las dos flechas apuntan a lados distintos, el promedio es corto: los errores se cancelan. Si apuntan igual, no se gana nada. **d** es la distancia entre las dos puntas: mide cuánto difieren los modelos, y se puede medir sin saber la respuesta.

La fórmula

- e₁, e₂Las flechas de error del equipo y de Prime. Su largo es su RMSE: r₁ y r₂.
- wEl peso del equipo (el de Prime es 1 − w). Usamos 0.6.
- dLa distancia entre las puntas = cuánto difieren las dos predicciones.
- − w(1−w)d²El premio por mezclar: siempre resta. Crece si los modelos son más distintos.

### Elegir w

Con la fórmula y la d real entre los dos modelos en el test se puede dibujar el puntaje para cada w. La curva es plana entre 0.6 y 0.75: elegimos 0.6. Los puntos rojos son puntajes medidos en Kaggle.

Peso del equipo w =

## Paso 9 · La corrección del sesgo reciente (δ)

La idea

Si en las últimas dos semanas tu reloj se atrasó 2 minutos, lo corriges; pero cada día le crees un poco menos a esa medición, porque las cosas cambian. Julio es temporada seca y el error de los modelos cambia de mes a mes: el error de la segunda quincena de junio dice más sobre julio que el promedio de febrero a junio. Lo sumamos, al 30 % y apagándose en 5 semanas.

- ēh(p)El error promedio (WRF − Prime) del 16 al 30 de junio en ese píxel a esa hora: el mismo cálculo del sesgo del Paso 1, pero con datos recientes.
- dDías desde el 1 de julio.
- α(d)Cuánto le creemos: 0.29 el 2 de julio, 0.15 a mediados de julio, 0.01 el 4 de agosto.
- 0.3Probado en Kaggle: con 0.3 sube; con 0.6 baja.

## Resultado: cada paso sumó

Puntaje público en Kaggle de las entregas, de la más simple a la final:

Entrega final

0.50680

0.6 × equipo + 0.4 × Prime + δ

En validación, el error típico de temperatura bajó de 3.7 °C (GFS estirado) a 0.8 °C (redes).

## Glosario

P (predicción)

Los 4 mapas que entregamos para una hora: lo que decimos que habrá en cada píxel.

GFS

Pronóstico global de EE. UU.; aquí, cuadros de 0.25° (\~27 km).

WRF

Modelo regional que simula la atmósfera a 3 km; es la respuesta que imitamos.

Píxel

Un cuadradito de 3 km del mapa fino.

UTC

Hora universal; en Lima son 5 horas menos (00 UTC = 19:00).

Sesgo

Error que se repite siempre en el mismo sentido en un lugar y hora.

Interpolar

Rellenar valores intermedios mezclando a los vecinos según su cercanía.

Red neuronal

Función con muchos pesos ajustables que aprende de ejemplos.

Peso (θ)

Cada perilla interna de la red.

Convolución

Una lupa de 3 × 3 que recorre el mapa multiplicando y sumando con 9 pesos aprendidos.

Canal

Cada mapa que produce una lupa. La U-Net trabaja con 48 a 96 a la vez.

Atajo

Conexión que lleva el mapa fino de la bajada a la subida de la U, para no perder el detalle.

Gradiente

La pendiente del error respecto a cada perilla: dice hacia dónde moverla.

Semilla

Número que fija el azar del entrenamiento: pesos iniciales, orden de las horas y dropout.

Época

Una pasada completa por los datos de entrenamiento.

Lote

Grupo de 32 ejemplos (horas sueltas de días distintos) que la red mira en un paso.

Tasa de aprendizaje

Qué tan grande es cada paso al ajustar los pesos.

Dropout

Apagar neuronas al azar al entrenar para que no memorice.

EMA

Promedio móvil de los pesos: una red más estable.

Ridge

Regresión lineal con freno a los pesos grandes.

RMSE

Error típico: raíz del promedio de los errores al cuadrado.

Validación

Días guardados (16–30 jun) para medir sin hacer trampa.

Mezcla (ensamble)

Promedio pesado de varios modelos.

Todas las cifras salen de nuestros experimentos: validación 16–30 jun 2024 y puntajes públicos de Kaggle. Los mapas son de una hora de validación que las redes no vieron al entrenar. Lo que es ejemplo o simulación lo dice debajo de su figura.