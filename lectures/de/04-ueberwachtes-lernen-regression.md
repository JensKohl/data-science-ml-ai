---
id: "04"
order: 4
act: 2
title: "Überwachtes Lernen I: Regression"
subtitle: "Verlustfunktionen, Gradient Descent & Regularisierung"
leitfrage: "Wie lernt ein Modell selbständig aus Beispielen und eigenen Fehlern präzise Vorhersagen zu treffen, ohne auswendig zu lernen?"
duration: "90 Min"
hasSlides: true
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

In den ersten drei Wochen dieses Kurses lag noch kein einziges vorab bekanntes Zielergebnis vor, aus dem eine Maschine eine Vorhersageformel hätte lernen können: In [Vorlesung 02](/02-grundlagen-data-science/) untersuchten *Menschen* Datensätze explorativ mit Kennzahlen und Diagrammen; in [Vorlesung 03](/03-unueberwachtes-lernen/) gruppierte erstmals der *Algorithmus* unbeschriftete Merkmale $X$ selbständig nach Abständen, Dichten und Nachbarschaften. Mit **Teil II (Klassisches Machine Learning)** vollziehen wir heute den Schritt, der die meisten wirtschaftlichen, medizinischen und technischen KI-Anwendungen im Alltag antreibt: Zu jedem historischen Datenpunkt $x_i$ kennen wir nun auch die tatsächliche Antwort $y_i$ (*Label* oder *Zielvariable*).

Damit beginnt das **überwachte Lernen (*Supervised Learning*)**, und zwar mit seiner ältesten und zugleich grundlegendsten Disziplin: der **Regression**, also der Vorhersage **stetiger Zahlenwerte** ($y \in \mathbb{R}$). Immer dann, wenn eine Anwendung im Alltag keine bloße Kategorie, sondern eine konkrete Zahl schätzt, arbeitet im Hintergrund ein Regressionsmodell:
- **Wohnungs- und Immobilienbewertung:** Wenn Immobilienportale, Banken oder Städte aus Wohnfläche, Baujahr, Lagekoordinaten und Nachbarschaftseinkommen einen erwarteten Kauf- oder Mietpreis in Euro bzw. Dollar berechnen, lösen sie ein Regressionsproblem [@pace1997california].
- **Lieferzeit- und Ankunftsprognosen (ETA):** Wenn Navigations- oder Lieferdienste Ihnen *„Ankunft in 17 Minuten“* anzeigen, schätzt ein auf Millionen vergangener Fahrten trainiertes Regressionsmodell aus Streckenlänge, Tageszeit, Wetter und aktueller Verkehrsdichte die verbleibende Fahrzeit in Sekunden.
- **Stromnetz- und Bedarfsplanung:** Energieversorger sagen den Stromverbrauch und die Solar- bzw. Windeinspeisung der nächsten 24 Stunden in Megawatt voraus, damit Kraftwerke und Speicher rechtzeitig geregelt werden; Bäckereien und Handelsketten schätzen den Tagesabsatz verderblicher Waren, um Überproduktion zu vermeiden.
- **Medizin und Psychologie:** Von der individuell angepaßten Medikamentendosierung in Milligramm bis zur Prognose klinischer Belastungs- oder Testergebnisse auf kontinuierlichen Skalen bilden Regressionsmodelle das Rückgrat quantitativer Forschung [@james2023islp].

Warum sollten Sie die Mechanik dieses Kapitels auch dann beherrschen, wenn Sie später mit tiefen neuronalen Netzen oder großen Sprachmodellen arbeiten? Weil die drei Bausteine, die wir heute an einem einfachen, klaren Modell einführen, nämlich **Vorhersagefunktion**, **Verlustfunktion (*Loss Function*)** und **Gradientenabstieg (*Gradient Descent*)**, in nahezu identischer Form das Training modernster Deep-Learning-Systeme steuern. Wer an einer einfachen Geraden verstanden hat, wie ein Modell seine eigenen Fehler mißt, wie die **Lernrate $\eta$** den Abstieg ins Fehlerminimum lenkt und wie **Regularisierung** das Auswendiglernen von Zufallsrauschen bremst, versteht das Grundprinzip fast aller lernenden Maschinen.

:::slides-only{minutes="3" subtitle="Motivation & Alltagsrelevanz"}
### Willkommen in Teil II: Wo Regressionsmodelle täglich Zahlen vorhersagen
- **Brücke aus VL 01 bis 03:** Bisher betrachteten wir verschiedene Merkmale $X$ ohne einen Lösungswert $y$; jetzt lernt der Algorithmus aus Paaren **$(X, y)$ mit bekannter Zielgröße $y$** (*Supervised Learning*).
- **Regression heißt: eine stetige Zahl ($y \in \mathbb{R}$) vorhersagen:**
  - **Immobilien & Mieten:** Erwarteter Marktpreis aus Fläche, Alter, Einkommen und Lage [@pace1997california].
  - **Navigation & Logistik:** Ankunftszeit (*Estimated Time of Arrival*) auf die Minute genau.
  - **Energie & Handel:** Stromlast in Megawatt für morgen; Absatzmenge frischer Lebensmittel.
  - **Medizin & Psychologie:** Individuelle Wirkstoffdosis oder kontinuierliche Testwerte [@james2023islp].

> Statt Regeln von Hand zu programmieren, lernt ein Regressionsmodell aus historischen Beispielen $(X, y)$ selbständig eine Formel, die für neue Fälle einen konkreten Zahlenwert schätzt.
<!-- notes -->
Den Übergang in Teil II bewußt markieren: In VL 03 hat K-Means Gruppen gebildet, wußte aber nicht, ob eine Gruppe „teuer“ oder „günstig“ heißt. Ab heute geben wir dem Algorithmus historische Beispiele samt echter Antwort y (z. B. tatsächliche Verkaufspreise) und verlangen eine Vorhersageformel für neue, ungesehene Fälle.
:::

### Überwachtes vs. unüberwachtes Lernen im Vergleich

Den grundlegenden Unterschied zwischen dem unüberwachten Lernen aus der Vorwoche und dem überwachten Lernen faßt Abbildung 1 zusammen (nach Gröner & Heinecke [@groener2019kollege]): Überwachtes Lernen liefert präzise, direkt überprüfbare Vorhersagen und klare Fehlermetriken, verlangt dafür aber verläßliche, oft kostspielig gemessene Zielwerte (*Labeln*). Zudem kann ein überwachtes Modell nur Zusammenhänge innerhalb des Werte- und Erfahrungsraums verallgemeinern, den die Trainingsdaten tatsächlich abdecken.

:::slides-and-book{minutes="3" subtitle="Einordnung Teil II" title="Vergleich überwachtes mit unüberwachtem Lernen"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/diagrams/04-supervised-vs-unsupervised.drawio.svg" alt="Tabellarische Gegenüberstellung von überwachtem und unüberwachtem Lernen nach Eingabe, Eignung, Vorgehen, Ausgabe, Hauptanwendungen sowie Vor- und Nachteilen" />
<span><strong>Abbildung 1:</strong> Gegenüberstellung von überwachtem und unüberwachtem Lernen, eigene Darstellung nach S. Gröner &amp; S. Heinecke [@groener2019kollege].</span>
</div>
<div class="ml-card">
<strong>Vorteile &amp; Kosten des überwachten Lernens</strong>
<ul class="ml-pm-list">
<li class="ml-pm-plus"><strong>Klare Erfolgsmessung &amp; gezielte Prognose:</strong> Jede Vorhersage ŷ wird direkt mit dem wahren Zielwert y verglichen – für konkrete Zahlen (Regression, VL 04) oder Klassen (Klassifikation, VL 05).</li>
<li class="ml-pm-minus"><strong>Label-Aufwand &amp; blinder Fleck außerhalb des Trainingsraums:</strong> Verläßliche Zielwerte y kosten Zeit, Geld oder echte Messungen; was in den Trainingsdaten fehlt, läßt sich kaum sauber extrapolieren.</li>
</ul>
</div>
</div>

> Im unüberwachten Lernen sucht der Algorithmus Struktur ohne Richtig-oder-Falsch-Maßstab; im überwachten Lernen treibt die Minimierung des gemessenen Fehlers zwischen Vorhersage und realem Wert jeden Lernschritt an.
<!-- notes -->
Oben die Übersichtstabelle im Detail durchgehen, darunter die praktische Konsequenz zuspitzen: Sobald ein echtes Ziel y vorliegt, können wir Fehler exakt in Euro, Minuten oder Punkten ausrechnen und genau diese Fehlerzahl automatisch minimieren.
:::

Nach diesem vierten Kapitel können Sie:
1. **Regressionsprobleme** sauber von Klassifikationsaufgaben abgrenzen, den **End-to-End-Workflow** mit striktem **Train/Test-Split** sowie einer **Mittelwert-Baseline** aufsetzen und Modellparameter von Hyperparametern unterscheiden.
2. Die historische und mathematische Idee der **Kleinsten Quadrate** (Gauß 1795/1809, Legendre 1805) erklären sowie **MAE**, **MSE**, **RMSE** und **$R^2$** gezielt nach Ausreißerverhalten auswählen.
3. Den **Gradientenabstieg (*Gradient Descent*)** anschaulich und formal nachvollziehen, die Auswirkung zu kleiner, optimaler und zu großer **Lernraten $\eta$** diagnostizieren und die Rolle der **Merkmalsskalierung** begründen.
4. Verschiedene Regressionsfamilien (**Lineare Regression**, **Polynom-Regression**, **k-NN-Regressor**, **Entscheidungsbaum**) an der verrauschten Sinuskurve vergleichen und entlarven, warum ein perfektes **Train-$R^2 = 1{,}00$** eine gefährliche Täuschung sein kann.
5. **Overfitting** durch **Ridge- ($L_2$)** und **Lasso-Regularisierung ($L_1$)** bändigen sowie auf dem realen **California-Housing-Datensatz** ein mehrstufiges Bewertungsmodell entwickeln und kritisch interpretieren.

---

## Kurze Einführung

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# Kurze Einführung
## Regression, Workflow & der Lernzyklus eines Modells
:::

### Zahlen vorhersagen statt Klassen trennen (und wann Regression scheitert)

Innerhalb des überwachten Lernens entscheidet allein der **Datentyp der Zielvariable $y$**, welche der beiden Hauptaufgaben vorliegt [@james2023islp]:
- **Regression (Fokus dieser Vorlesung):** Die Zielgröße $y$ ist ein **stetiger numerischer Wert**, etwa eine Kaltmiete in Euro (1.180 €), ein Immobilienwert in Dollar (245.000 \$), eine Temperatur in Grad Celsius (18,4 °C) oder eine Lieferdauer in Minuten. Zwischen zwei Werten sind beliebig feine Zwischenstufen sinnvoll, und ein Vorhersagefehler von 10 € ist objektiv besser als ein Fehler von 500 €.
- **Klassifikation (Fokus von [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/)):** Die Zielgröße $y$ ist eine **diskrete Kategorie oder Klasse**, etwa *Spam / Kein Spam*, *Kreditrückzahlung ja / nein* oder *Handschriftziffer 0 bis 9*. Dort gibt es kein natürliches „fast richtig zwischen Katze und Hund“, sondern Klassenzugehörigkeiten und Wahrscheinlichkeiten; wir starten dazu nächste Woche mit der **Logistischen Regression** als einfachstem linearen Klassifikator.

Mindestens ebenso wichtig wie die formale Definition ist ein früher Realitätscheck: **Nicht jede Zahlenreihe läßt sich durch Regression sinnvoll vorhersagen.** Ein klassisches Beispiel ist der Versuch, den morgigen Aktienkurs allein aus den Kursen der vergangenen Tage per Regression vorherzusagen. Auf historischen Trainingscharts sieht eine solche Kurve oft scheinbar treffsicher aus, weil das Modell schlicht lernt, den heutigen Kurs als Schätzwert für morgen fortzuschreiben. Auf echten zukünftigen Kursänderungen bricht die Prognose jedoch regelmäßig zusammen: In weitgehend effizienten Finanzmärkten sind bekannte Informationen bereits im aktuellen Preis enthalten, so daß kurzfristige Preisänderungen einem nahezu unvorhersagbaren Zufallspfad (*Random Walk*) folgen. Ein Regressionsmodell kann nur dort verallgemeinern, wo zwischen den Merkmalen $X$ und der Zielgröße $y$ ein **stabiler, über die Zeit tragfähiger Zusammenhang** existiert und das Signal stärker ist als das Zufallsrauschen [@domingos2012].

:::slides-only{minutes="3" subtitle="Abgrenzung & Realitätscheck"}
### Regression vs. Klassifikation (und wo Regression scheitert)
<div class="ml-cols">
<div class="ml-card">
<strong>Regression (heute, VL 04): Zahl y ∈ ℝ</strong>
<ul>
<li>Zielgröße ist <strong>kontinuierlich meßbar</strong> (Euro, Minuten, Megawatt, Milligramm).</li>
<li>Abstand zählt direkt: 20 € daneben ist viel besser als 400 € daneben.</li>
<li>Modelle legen eine <strong>glatte oder gestufte Funktion</strong> f(X) ≈ y durch den Raum.</li>
</ul>
</div>
<div class="ml-card">
<strong>Klassifikation (VL 05): Klasse y ∈ {0, 1, …}</strong>
<ul>
<li>Zielgröße ist ein <strong>diskretes Etikett</strong> (<em>Krank / Gesund</em>, <em>Kauf / Kein Kauf</em>).</li>
<li>Modelle legen eine <strong>Entscheidungsgrenze</strong> zwischen Kategorien (Start in VL 05: <em>Logistische Regression</em>).</li>
<li><strong>Warnung Zufallspfade:</strong> Wo echtes Signal fehlt (z. B. reine Tages-Aktienkurse), lernt auch die beste Regression nur Scheinmuster!</li>
</ul>
</div>
</div>

> **Grundsatz:** Prüfen Sie vor jedem Modellbau zuerst den Datentyp von $y$ und ob die Merkmale $X$ fachlich überhaupt einen stabilen Zusammenhang mit $y$ aufweisen [@james2023islp].
<!-- notes -->
Die Aktienkurs-Warnung aus den Originalfolien kommt bei Studierenden immer sehr gut an: Viele wollen als Semesterprojekt Bitcoin- oder Aktienkurse aus dem Chart vorhersagen. Sofort klarstellen: Ohne echtes kausales oder strukturelles Signal in X kann kein Algorithmus die Zukunft erraten.
:::

### Der überwachte ML-Workflow: Train/Test-Split und die Pflicht zur Baseline

In der Praxis besteht überwachtes Lernen niemals nur aus dem Aufruf `model.fit(X, y)`. Wie Abbildung 2 verdeutlicht, bildet das Training mit offenen Gewichten lediglich **Phase 3** zwischen Datenarbeit und EDA (**Phase 1**, [Vorlesung 02](/02-grundlagen-data-science/)), sauberer Aufbereitung samt Datenaufteilung (**Phase 2**), einmaliger Prüfung mit eingefrorenem Modell auf dem Testtresor (**Phase 4**, vertieft in [Vorlesung 06](/06-modell-evaluation/)) sowie laufendem Betrieb und Monitoring (**Phase 5**: klassisches MLOps in [Vorlesung 06](/06-modell-evaluation/), produktive Agenten-Stacks in [Vorlesung 12](/12-agentic-ai/)).

Damit uns das Modell bei der Evaluation nicht täuscht, gelten ab heute zwei eiserne Spielregeln für den gesamten restlichen Kurs:
1. **Strikte Trennung in Trainings- und Testdaten (`train_test_split`):** Stellen Sie sich die Vorbereitung auf die theoretische Führerscheinprüfung vor. Wenn der Prüfer Ihnen am Prüfungstag exakt dieselben 30 Übungsbögen vorlegt, die Sie am Vorabend samt Lösungsbuch auswendig gelernt haben, erzielen Sie null Fehlerpunkte; im echten Straßenverkehr scheitern Sie dennoch an der ersten ungewohnten Kreuzung. Genau deshalb legen wir vor **jedem** Training einen Teil der Daten (typischerweise **20 %**) als unberührte **Testmenge** in den Tresor. Das Modell (inklusive jeder Skalierung!) darf ausschließlich auf den **80 % Trainingsdaten** lernen; sein wahres Können beweist es erst auf den ungesehenen Testdaten [@james2023islp].
2. **Immer zuerst eine triviale Baseline schlagen:** Bevor Sie komplexe Verfahren feiern, berechnen Sie die einfachste denkbare Schätzung ohne jedes Merkmal $X$: Für jedes neue Objekt sagen Sie stur den **Durchschnitt $\bar{y}_{\text{Train}}$ der Trainingszielwerte** voraus (z. B. den mittleren Wohnungspreis aller Trainingswohnungen). Jedes Machine-Learning-Modell, das auf den Testdaten nicht spürbar genauer schätzt als dieser simple Mittelwert, ist für die Praxis wertlos.

:::slides-and-book{minutes="3" subtitle="Workflow & Spielregeln" title="5-Phasen-Ablauf, Train/Test-Split & Mittelwert-Baseline"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/diagrams/04-ml-lebenszyklus-5-phasen.drawio.svg" alt="Fünfphasiges Ablaufdiagramm des überwachten Machine Learning: 1. Daten und EDA (VL 02); 2. Aufbereiten und Split in Trainings-, Validierungs- und zurückgehaltene Testdaten samt Pipeline; 3. Training und Tuning mit offenen Gewichten (Kern von VL 04 und VL 05); 4. Prüfung und Urteil mit fest eingefrorenen Gewichten auf X_test (Kern von VL 06); 5. Live-Betrieb mit API-Inferenz, Monitoring und Retraining" />
<span><strong>Abbildung 2:</strong> Einheitlicher 5-Phasen-Ablauf (Teil II) – Daten &amp; EDA (VL 02) → Split → Training (VL 04–05) → eingefrorene Prüfung &amp; MLOps (VL 06) → Betrieb (VL 12), eigene Darstellung nach CRISP-DM (Chapman et al. [@chapman2000crispdm]) und Amershi et al. [@amershi2019se4ml].</span>
</div>
<div class="ml-card">
<strong>Zwei eiserne Regeln: Train/Test-Split &amp; Mittelwert-Baseline</strong>
<ul>
<li><strong>Regel 1 – Train/Test-Split (Prüfungsbogen-Prinzip):</strong> Skalierer und Gewichte lernen nur auf den <strong>80 % Trainingsdaten</strong>; die <strong>20 % Testdaten</strong> bleiben bis zur Endprüfung verschlossen und messen echte <em>Generalisierung</em>.</li>
<li><strong>Regel 2 – Mittelwert-Baseline ȳ<sub>Train</sub>:</strong> Simpelste Referenz ohne Merkmale (immer den Trainingsdurchschnitt ŷ = ȳ raten). Erst was diese Baseline auf den <strong>Testdaten</strong> klar schlägt, hat etwas gelernt!</li>
</ul>
</div>
</div>

> **Praxisregel:** Wer auf denselben Daten testet, auf denen er trainiert hat, mißt kein Textverständnis, sondern ein fotografisches Gedächtnis.
<!-- notes -->
Die Führerschein-Analogie sitzt sofort: Niemand würde einen Fahrschüler bestehen lassen, nur weil er bekannte Bögen wiedererkennt. Genauso darf ein ML-Modell niemals auf Trainingsdaten benotet werden. Und die Mittelwert-Baseline verhindert, daß man sich über einen RMSE freut, den ein simpler Taschenrechner-Durchschnitt ebenfalls geschafft hätte.
:::

In Python mit `scikit-learn` umfaßt dieses saubere Grundgerüst inklusive Baseline nur wenige Zeilen:

```python
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
model = LinearRegression().fit(X_train, y_train)
```

Beachten Sie die Reihenfolge: `train_test_split` steht **vor** jedem `.fit(...)`. Der Parameter `random_state=42` legt dabei den Startwert (*Seed*) des Pseudozufallszahlengenerators fest, so daß die 80/20-Aufteilung bei jedem erneuten Ausführen exakt identisch und damit **reproduzierbar** ausfällt (die Zahl 42 selbst ist technisch beliebig und eine humorvolle Informatik-Konvention nach *Per Anhalter durch die Galaxis*). Der `DummyRegressor(strategy="mean")` speichert lediglich den Mittelwert von `y_train` und dient als nüchterner Maßstab, gegen den sich `LinearRegression` und alle späteren Verfahren auf `X_test, y_test` behaupten müssen.

An dieser Trennung zwischen Übungs- und Prüfungsdaten hängen drei Schlüsselbegriffe, die uns ab sofort durch alle weiteren Vorlesungen begleiten und in Abbildung 3 gegenübergestellt sind [@domingos2012; @james2023islp]:
- **Underfitting (*Unteranpassung*):** Wie ein Prüfling, der kaum gelernt hat, ist das Modell **zu einfach gebaut**, um den wahren Zusammenhang der Realität abzubilden; es schneidet schon auf den Trainingsdaten und ebenso auf den Testdaten schwach ab (kaum besser als die Mittelwert-Baseline).
- **Overfitting (*Überanpassung / Auswendiglernen*):** Wie ein Prüfling, der alte Übungsbögen samt Druckfehlern Wort für Wort auswendig lernt, paßt sich ein zu komplexes Modell an zufällige Ausreißer der Trainingsdaten an; auf den Trainingsdaten glänzt es nahezu fehlerfrei, auf neuen Testdaten bricht es jedoch ein.
- **Generalisierung (*Verallgemeinerung*):** Das eigentliche Ziel jedes Machine-Learning-Modells: Es erfaßt die zugrundeliegende Gesetzmäßigkeit so treffend, daß es sowohl die Mittelwert-Baseline deutlich schlägt als auch auf **ungesehenen Testdaten** zuverlässige Vorhersagen liefert (wir greifen dieses Spannungsfeld weiter unten bei der Regularisierung sowie in [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/) und [Vorlesung 06](/06-modell-evaluation/) vertieft wieder auf).

:::slides-and-book{minutes="3" subtitle="Das Grunddilemma" title="Underfitting, Optimum & Overfitting"}
<div class="ml-fig-stack ml-fig-compact">
<div class="ml-img-card">
<img src="/figures/04-underfit-optimal-overfit.png" alt="Dreiteilige Grafik mit gestrichelter horizontaler Mittelwert-Baseline (R2 = 0,00), blauen Trainingspunkten und weißen Testpunkten: 1. Underfit mit zu einfacher Gerade (Train-R2 0,43, Test-R2 0,54); 2. Optimal mit glattem Bogen (Train-R2 0,92, Test-R2 0,89); 3. Overfit mit 11 Freiheitsgraden, die jeden Trainingspunkt exakt treffen (Train-R2 1,00), aber auf Testpunkten und an den Rändern stark ausschlagen (Test-R2 0,76)" />
<span><strong>Abbildung 3:</strong> Underfit, optimale Generalisierung und Overfit im Vergleich zur Mittelwert-Baseline ȳ (eigene Darstellung nach ISLP [@james2023islp]).</span>
</div>
<div class="ml-card">
<strong>Diagnose über Baseline, Training &amp; Test</strong>
<ul>
<li><strong>Underfit (zu einfach):</strong> Bildet die Realität kaum ab; Trainings- und Testgüte bleiben nahe der Baseline ȳ.</li>
<li><strong>Optimal (Generalisierung):</strong> Trainings- und Testgüte liegen beide klar über ȳ und ungefähr gleich hoch.</li>
<li><strong>Overfit (zu viele ungebremste Freiheitsgrade):</strong> Trifft Trainingspunkte fast perfekt (Train-R² = 1,00), bricht auf Testdaten aber ein – Gegenmittel: mehr Daten oder <strong>Regularisierung</strong>!</li>
</ul>
</div>
</div>

> **Faustregel:** Ein Modell generalisiert erst dann sauber, wenn Trainings- **und** Testgüte beide deutlich über der Mittelwert-Baseline liegen und dabei ungefähr gleich hoch ausfallen (kleine Lücke zwischen Training und Test).
<!-- notes -->
Oben im Dreierbild zuerst die gestrichelte waagerechte Linie zeigen: Das ist unsere Mittelwert-Baseline ȳ (R² = 0,00). Links ist die Gerade zu simpel für den Bogen (Underfit). Rechts hat das Polynom 11 freie Gewichte für 12 blaue Trainingspunkte: Es trifft jeden blauen Punkt zu 100 % (Train-R² = 1,00!), verfehlt aber die weißen Testpunkte dazwischen und schießt am Rand steil weg.
:::

### Das einfachste Modell und sein Lernzyklus: Vorhersage, Residuum, Korrektur

Beginnen wir mit einem einzigen Eingabemerkmal $x$, etwa der Wohnfläche einer Mietwohnung in Quadratmetern, und suchen eine Formel für die monatliche Kaltmiete $y$ in Euro. Die **einfache lineare Regression (*Simple Linear Regression*)** nimmt an, daß sich der Zusammenhang näherungsweise durch eine Gerade beschreiben läßt [@james2023islp]:

$$\hat{y}_i = w \cdot x_i + b$$

Jedes Symbol in dieser kurzen Gleichung trägt eine feste Bedeutung, die uns durch den gesamten Kurs begleitet:
- **$x_i$ (Eingabemerkmal / *Feature*):** Der gemessene Wert der $i$-ten Wohnung, z. B. $60\,\text{m}^2$.
- **$\hat{y}_i$ (gesprochen „y-Dach“, Modellvorhersage / *Prediction*):** Was unsere Gerade für diese Wohnung schätzt, im Unterschied zum tatsächlich beobachteten Mietpreis $y_i$.
- **$w$ (Gewicht / Steigung / *Weight*):** Um wie viele Euro steigt die geschätzte Miete pro zusätzlichem Quadratmeter? Geometrisch dreht $w$ den Neigungswinkel der Geraden. (In der klassischen Statistik schreibt man oft $\beta_1$, im Machine Learning und Deep Learning fast durchgängig $w$.)
- **$b$ (Achsenabschnitt / *Bias* oder *Intercept*):** Der Grundbetrag der Geraden bei $x = 0$ (statistisch $\beta_0$), im Mietbeispiel anschaulich ein Sockelbetrag unabhängig von der Fläche; geometrisch verschiebt $b$ die gesamte Gerade parallel nach oben oder unten.
- **$e_i = y_i - \hat{y}_i$ (Residuum / Vorhersagefehler):** Die Abweichung zwischen tatsächlich beobachtetem Wert $y_i$ und unserer Modellvorhersage $\hat{y}_i$. Liegt eine Wohnung 120 € über der Geraden, beträgt ihr Residuum +120 €.

> **Hinweis: Warum braucht selbst das einfachste Modell zwingend beide Parameter $w$ und $b$?**
> - **Ohne Achsenabschnitt $b$** ($\hat{y} = w \cdot x$) wäre jede Gerade starr durch den Ursprung $(0, 0)$ gezwungen. Sobald es im Alltag einen fixen Sockelwert oder verschobene Skalen gibt (etwa 250 € Grundmiete oder Körpertemperatur um 37 °C), würde die erzwungene Ursprungsgerade schief durch die Punktwolke kippen.
> - **Ohne Gewicht $w$** ($\hat{y} = b$) bliebe das Modell eine waagerechte Linie auf Höhe der Mittelwert-Baseline $\bar{y}$ und würde das Eingabemerkmal $x$ vollständig ignorieren. Erst das Zusammenspiel aus **Verschiebung ($b$)** und **Steigung ($w$)** erlaubt es, Lage und Trend der Daten unabhängig voneinander zu treffen.

Unterscheiden Sie an dieser Stelle scharf zwischen zwei Begriffen, die in Prüfungen und Praxisgesprächen häufig verwechselt werden:
- **Modellparameter (*Model Parameters*, hier $w$ und $b$):** Interne Stellschrauben des Modells, die der Algorithmus während `.fit(X_train, y_train)` **automatisch aus den Daten lernt**. Ein kleines Mietmodell hat zwei Parameter; ein großes Sprachmodell hat Milliarden solcher Gewichte $w$.
- **Hyperparameter (*Hyperparameters*, z. B. Lernrate $\eta$, Polynomgrad $d$, Nachbarzahl $k$ oder Straffaktor $\alpha$):** Übergeordnete Bau- und Trainingsvorgaben, die **Sie als Mensch vor dem Training festlegen** und über Validierungsdaten abstimmen.

:::slides-only{minutes="3" subtitle="Grundbegriffe"}
### Anatomie eines Regressionsmodells: Gleichung, Residuum & Parameter
<div class="ml-cols">
<div class="ml-card">
<strong>Die lineare Modellgleichung: ŷ = w · x + b</strong>
<ul>
<li><strong>x:</strong> Eingabemerkmal (z. B. Wohnfläche in m²).</li>
<li><strong>ŷ („y-Dach“):</strong> Vom Modell geschätzter Zielwert.</li>
<li><strong>w (Gewicht / Steigung):</strong> Stärke und Richtung des Einflusses von x; dreht die Gerade (z. B. +13,50 €/m²).</li>
<li><strong>b (Bias / Grundwert):</strong> Startniveau ohne Einfluß von x; verschiebt die Gerade nach oben/unten.</li>
<li><strong>Residuum e<sub>i</sub> = y<sub>i</sub> − ŷ<sub>i</sub>:</strong> Abweichung zwischen realem Wert y<sub>i</sub> und Vorhersage ŷ<sub>i</sub>.</li>
</ul>
</div>
<div class="ml-card">
<strong>Modellparameter vs. Hyperparameter</strong>
<ul>
<li><strong>Modellparameter (w, b):</strong> Werden vom Algorithmus <em>während des Trainings automatisch</em> aus den Daten gelernt.</li>
<li><strong>Hyperparameter (η, Grad d, Nachbarn k, α):</strong> Legt der <em>Mensch vor dem Training</em> als Rahmenbedingung fest!</li>
</ul>
</div>
</div>

> **Das Wichtigste in Kürze:** Lernen heißt hier, die Parameter $w$ und $b$ schrittweise so anzupassen, daß die Abweichungen zwischen Vorhersage und realem Wert möglichst klein werden.
<!-- notes -->
Den Unterschied Parameter vs. Hyperparameter ganz klar verankern: w und b sucht der Computer selbst; wie steil ein Baum wachsen darf (max_depth) oder wie groß die Lernschritte η sind, stellen wir als Ingenieure außen am Regler ein.
:::

Wie findet der Computer nun aus anfangs völlig falschen Werten für $w$ und $b$ Schritt für Schritt die beste Gerade? Abbildung 4 zeigt den **universellen Lernzyklus des überwachten Lernens**: Nach dem einmaligen Abspalten der Testdaten (Schritt 0) durchläuft das Training eine Rückkopplungsschleife aus **Vorhersage berechnen** (Schritt 1), **Gesamtabweichung zwischen Modellvorhersagen $\hat{y}_i$ und wahren Zielwerten $y_i$ in einer Verlustzahl $\mathcal{L}$ bündeln** (Schritt 2) und **Gewichte entgegen der Fehlerrichtung korrigieren** (Schritt 3). Dieser Trainingsdurchlauf aus Schritt 1 bis 3 wird nicht nur einmal ausgeführt, sondern über viele Wiederholungen (**Epochen**) hinweg durchlaufen, bis sich der Verlust kaum noch weiter senken läßt; erst ganz am Ende wird die fertige Formel einmalig auf den ungesehenen Testdaten geprüft (Schritt 4).

:::slides-and-book{minutes="3" subtitle="Der Lernmotor" title="Wie lernt ein Modell überhaupt? Der 4-Schritt-Lernzyklus"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/04-supervised-lernzyklus.drawio.svg" alt="Ablaufdiagramm des überwachten Lernzyklus: Links Schritt 0 mit gelabelten Daten (X, y), 80/20-Train-Test-Split und Mittelwert-Baseline; in der Mitte die Trainingsschleife aus 1. Vorhersage y-Dach berechnen, 2. Fehler messen über Verlustfunktion L und 3. Gewichte per Gradient Descent korrigieren; rechts Schritt 4 mit der einmaligen Generalisierungsprüfung auf den ungesehenen Testdaten" />
<span class="ml-caption">Abbildung 4: Der geschlossene Regelkreis des überwachten Lernens über mehrere Trainingsdurchläufe (Epochen, Mitte) und die strikt getrennte Abschlußprüfung auf den Testdaten (rechts).</span>
</div>

> **Kernbotschaft:** Jedes überwachte Training wiederholt drei Fragen: *Was sagt mein Modell aktuell voraus? Wie weit weicht es insgesamt von den wahren Zielwerten $y$ ab? Und in welche Richtung muß ich die Gewichte drehen, damit diese Abweichung sinkt?*
<!-- notes -->
Mit dem Finger einmal durch die Schleife in der Mitte gehen: 1. Raten mit aktuellem w und b → 2. Fehler ausrechnen (Loss) → 3. Richtung zum kleineren Fehler bestimmen (Gradient) und w, b ein Stück nachstellen. Genau dieselbe Schleife trainiert später in VL 07 PyTorch-Netze und in VL 10 Transformer!
:::

---

## Detaillierung

*Stufe 2: Anwendung & Methodik (mit optionalen Stufe-3-Vertiefungen)*

:::slides-only{layout="section" minutes="0.5"}
# Verlustfunktionen & Gütemaße
## Wie ein Modell seine eigenen Fehler mißt
:::

### Von Gauß und Legendre zu modernen Verlustfunktionen: MAE, MSE und RMSE

Wenn unsere Gerade bei zehn Wohnungen teils um +80 € zu niedrig und teils um −80 € zu hoch liegt, dürfen wir die einzelnen Residuen $e_i = y_i - \hat{y}_i$ nicht einfach unvorbereitet aufsummieren: Positive und negative Fehler würden sich gegenseitig zu null wegheben, so daß selbst eine völlig unbrauchbare waagerechte Linie rechnerisch „fehlerfrei“ erschiene. Wir müssen jedes Residuum vor dem Mitteln positiv machen.

Genau vor diesem Problem standen Ende des 18. Jahrhunderts die Astronomen bei der Bahnbestimmung von Kometen und neu entdeckten Himmelskörpern aus fehlerbehafteten Teleskopmessungen. Die erste gedruckte Veröffentlichung der **Methode der kleinsten Quadrate (*Method of Least Squares*)** legte der französische Mathematiker **Adrien-Marie Legendre** im Jahr 1805 vor (*„Sur la Méthode des moindres quarrés“*) [@legendre1805]. Unabhängig davon hatte der erst achtzehnjährige **Carl Friedrich Gauß** dasselbe Prinzip bereits 1795 in Göttingen entwickelt und praktisch eingesetzt, bekannt geworden durch seine präzise Wiederentdeckung des Zwergplaneten *Ceres* im Jahr 1801; seine vollständige wahrscheinlichkeitstheoretische Begründung veröffentlichte Gauß 1809 in der *Theoria motus corporum coelestium* [@gauss1809]. Gauß und Legendre quadrierten jeden Einzelfehler $e_i^2$, weil eine Quadratsumme überall glatt differenzierbar ist und ein eindeutiges Minimum besitzt.

In der heutigen Machine-Learning-Praxis begegnen Ihnen drei eng verwandte Fehlermaße über $n$ Beobachtungen:

1. **Mittlerer absoluter Fehler (*Mean Absolute Error*, MAE):**
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^{n} \lvert y_i - \hat{y}_i \rvert$$
   Der MAE nimmt den Betrag jedes Fehlers und mittelt ihn direkt in der Originaleinheit der Zielgröße (z. B. Euro). Ein Fehler von 200 € wiegt exakt doppelt so schwer wie ein Fehler von 100 €. Dadurch ist der MAE **unmittelbar verständlich** und **robust gegenüber einzelnen extremen Ausreißern**.
2. **Mittlerer quadratischer Fehler (*Mean Squared Error*, MSE):**
   $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$
   Die klassische Gauß-Legendre-Verlustfunktion [@legendre1805; @gauss1809] quadriert jeden Einzelfehler vor dem Aufsummieren und Mitteln und ist die **Standard-Verlustfunktion beim Modelltraining**. Ihre glatte Parabelform mit überall stetiger Ableitung bringt für das automatische Lernen zwei Vorteile. Erstens besitzt eine Parabel genau **ein** eindeutiges Tal ohne irreführende Nebenmulden. Zweitens hat sie im Gegensatz zum Betrag $\lvert e \rvert$ keinen spitzen Knick bei null, sondern wird zum Minimum hin immer flacher; der Optimierer kennt überall die genaue Abstiegsrichtung und bremst nahe am Ziel von selbst sanft ab. Zugleich bestraft das Quadrieren große Abweichungen überproportional: Ein Fehler von 1.000 € zählt nicht zehnmal, sondern **hundertmal** so stark wie ein Fehler von 100 € ($1.000^2 = 1.000.000$ gegen $100^2 = 10.000$).
3. **Wurzel des mittleren quadratischen Fehlers (*Root Mean Squared Error*, RMSE):**
   $$\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$$
   Zieht man am Ende die Quadratwurzel aus dem MSE, liegt der Gesamtfehler wieder direkt auf derselben Skala wie die Zielgröße $y$ (etwa Euro, Minuten oder Dollar), behält aber die scharfe Bestrafung großer Einzelfehler bei. Deshalb ist der RMSE neben dem MAE die meistberichtete Evaluationsmetrik in Berichten und Wettbewerben.

:::slides-only{minutes="3" subtitle="Fehler messen"}
### Von Gauß (1795/1809) & Legendre (1805) zu MAE, MSE & RMSE
- **Historischer Ursprung:** Methode der kleinsten Quadrate, **1805** erstmals publiziert von **A.-M. Legendre** [@legendre1805]; bereits **1795** von **C. F. Gauß** verwendet und **1809** wahrscheinlichkeitstheoretisch begründet [@gauss1809].
- **Wie die drei Standard-Fehlermaße Einzelfehler über $n$ Punkte zusammenfassen:**
  - **MAE** $= \frac{1}{n}\sum \lvert y_i - \hat{y}_i \rvert$: Addiert und mittelt die einfachen Beträge aller Abweichungen $\rightarrow$ gewichtet linear, **robust gegen Ausreißer**.
  - **MSE** $= \frac{1}{n}\sum (y_i - \hat{y}_i)^2$: Quadriert jeden Einzelfehler vor dem Aufaddieren $\rightarrow$ **glatte Kurve ohne Knick** (überall eindeutige Steigung für die Optimierung!), bestraft große Fehler quadratisch.
  - **RMSE** $= \sqrt{\text{MSE}}$: Zieht die Wurzel aus dem MSE $\rightarrow$ direkt auf der Originalskala von $y$ lesbar, bleibt empfindlich für große Ausreißer.

> **Faustregel:** Wenn ein einzelner grober Fehltreffer geschäftlich katastrophal wäre (z. B. Statik, Stromnetz), nutzen Sie **MSE/RMSE**; wenn fehlerhafte Ausreißer in den Daten stecken (z. B. Luxus-Penthouse im Mietspiegel), schützt **MAE**!
<!-- notes -->
Die Jahreszahlen zu Gauß und Legendre kurz erzählen: Gauß hat die Methode mit 18 Jahren (1795) schon gerechnet, aber erst 1809 publiziert, vier Jahre nach Legendre (1805), woraus einer der berühmtesten Prioritätsstreite der Wissenschaftsgeschichte entstand. Fachlich wichtig: MSE für glattes Optimieren, RMSE und MAE für die Interpretation in Euro!
:::

Was diese quadratische Gewichtung auf echten Daten anrichtet, zeigt Abbildung 5 an zehn regulären Mietwohnungen: Links minimiert die Kleinste-Quadrate-Gerade die Summe der gelb eingezeichneten Fehlerquadrate $(y_i - \hat{y}_i)^2$. Rechts kommt ein einziger extremer Datenpunkt hinzu, ein Luxus-Penthouse mit $98\,\text{m}^2$ für 3.450 € Kaltmiete. Weil ein einzelner Abstand von 1.900 € durch das Quadrieren mit $1.900^2 = 3{,}61\,\text{Mio.}$ in die Fehlersumme eingeht, kippt die gestrichelte MSE-Gerade steil nach oben, um diesen einen Punkt zu besänftigen, und verschlechtert dafür die Vorhersage für sämtliche normalen Wohnungen. Eine auf den **MAE** optimierte Gerade (grün) bleibt hingegen stabil mitten im regulären Mietmarkt. Das knüpft unmittelbar an [Vorlesung 02](/02-grundlagen-data-science/) an: Erst explorative Datenanalyse deckt auf, ob ein extremer Punkt ein Tippfehler oder ein echtes Sonderelement ist; danach wählen Sie bewußt die passende Verlustfunktion.

:::slides-and-book{minutes="3" subtitle="Ausreißer-Empfindlichkeit" title="Kleinste Quadrate vs. Ausreißer: MSE gegen MAE"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/04-mse-vs-mae-ausreisser.png" alt="Zweiteilige Grafik zu Mietwohnungen (Kaltmiete gegen Wohnfläche): Links zehn reguläre Wohnungen mit der Kleinste-Quadrate-Gerade und eingezeichneten gelben Fehlerquadraten; rechts dieselben zehn Wohnungen plus ein Luxus-Penthouse bei 98 Quadratmetern und 3.450 Euro, wobei die gestrichelte MSE-Gerade stark nach oben gezogen wird, während die grüne MAE-Gerade stabil durch die zehn regulären Wohnungen verläuft" />
<span class="ml-caption">Abbildung 5: Geometrische Deutung der Fehlerquadrate nach Legendre [@legendre1805] und Gauß [@gauss1809] (links) sowie der Einfluß eines einzelnen Ausreißers auf MSE gegenüber MAE (rechts).</span>
</div>

> **Entscheidungsregel:** Die Wahl zwischen MSE und MAE ist keine kosmetische Formelvorliebe, sondern legt fest, ob Ihr Modell extremen Einzelwerten hinterherläuft oder die typische Mehrheit abbildet.
<!-- notes -->
Links die gelben Quadrate zeigen: Daher stammt buchstäblich der Name „Kleinste Quadrate“, denn die Gerade wird so gedreht, daß die Gesamtfläche aller gelben Quadrate minimal wird. Rechts sieht man sofort, was ein einziges riesiges Quadrat bei 3.450 € anrichtet!
:::

### Wann ist ein Fehler klein genug? Bestimmtheitsmaß $R^2$ und Adjusted $R^2$

Angenommen, Ihr Modell meldet einen Test-RMSE von 420. Ist das hervorragend oder unbrauchbar? Ohne Kenntnis der Zielskala läßt sich die Frage nicht beantworten: Bei monatlichen Kaltmieten um 1.000 € wären 420 € Abweichung miserabel; bei Verkaufspreisen von Mehrfamilienhäusern um 2.500.000 € wären 420 € nahezu perfekt. Genau deshalb vergleicht das **Bestimmtheitsmaß $R^2$ (*Coefficient of Determination*)** den quadratischen Fehler unseres Modells direkt mit dem quadratischen Fehler der simplen **Mittelwert-Baseline $\bar{y}$** [@james2023islp]:

$$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2} = 1 - \frac{\text{MSE}_{\text{Modell}}}{\text{MSE}_{\text{Baseline}}}$$

Als dimensionslose Verhältniszahl macht $R^2$ Modelle über völlig verschiedene Einheiten hinweg vergleichbar:
- **$R^2 = 1{,}00$:** Alle Residuen sind null ($\hat{y}_i = y_i$); das Modell trifft jeden Punkt exakt *(Vorsicht: auf Trainingsdaten fast immer ein Warnsignal für Auswendiglernen!)*.
- **$R^2 = 0{,}70$:** Das Modell erklärt **70 % der Streuung (Varianz)** der Zielgröße, die ein bloßes Raten des Durchschnitts $\bar{y}$ offen ließe.
- **$R^2 = 0{,}00$:** Das Modell ist keinen Deut genauer als der konstante Durchschnittswert $\bar{y}$.
- **$R^2 < 0$ (auf ungesehenen Testdaten durchaus möglich!):** Die Vorhersagen des Modells liegen auf neuen Daten sogar weiter daneben als der simple Mittelwert $\bar{y}$, ein klassisches Symptom schweren Overfittings.

**Hintergrundwissen (*Adjusted $R^2$*):** Auf den **Trainingsdaten** besitzt das gewöhnliche $R^2$ einen blinden Fleck: Fügen Sie einer linearen Regression zehn völlig sinnlose Zufallsspalten hinzu (etwa die Schuhgröße des Maklers oder die heutige Lottozahl), kann das Trainings-$R^2$ mathematisch **niemals sinken**, sondern klettert durch zufällige Scheinkorrelationen leicht nach oben. Um diesen Selbstbetrug bei Vergleichen auf Trainingsdaten zu korrigieren, bestraft das **korrigierte Bestimmtheitsmaß (*Adjusted $R^2$*)** jedes zusätzliche Merkmal $p$, das keinen echten Erklärungsbeitrag liefert [@james2023islp]:

$$R^2_{\text{adj}} = 1 - (1 - R^2) \cdot \frac{n - 1}{n - p - 1}$$

Noch verläßlicher als jede Formelkorrektur auf Trainingsdaten bleibt im Machine Learning jedoch der Blick auf das **Test-$R^2$** (bzw. in [Vorlesung 06](/06-modell-evaluation/) auf die Kreuzvalidierung): Auf ungesehenen Daten entlarven sich nutzlose Zusatzmerkmale sofort selbst, weil der Testfehler steigt.

:::slides-only{minutes="3" subtitle="Modellgüte relativ zur Baseline"}
### Ist unser Fehler klein? Bestimmtheitsmaß $R^2$
<div class="ml-cols">
<div class="ml-card">
<strong>Warum R² statt bloßem RMSE?</strong>
<ul>
<li>Ein Fehler von 500 ist bei Hauskäufen winzig, bei Monatsmieten riesig.</li>
<li><strong>R² vergleicht unser Modell direkt mit der Mittelwert-Baseline ȳ</strong> [@james2023islp]:<br />
R² = 1 − (MSE<sub>Modell</sub> / MSE<sub>Baseline</sub>)</li>
<li><strong>Entscheidend bleibt das Test-R²:</strong> Auf Trainingsdaten steigt R² selbst durch nutzlose Zusatzspalten; erst Testdaten messen echte Generalisierung.</li>
</ul>
</div>
<div class="ml-card">
<strong>Wie lesen Sie den R²-Wert?</strong>
<ul>
<li><strong>R² = 1,00:</strong> Null Fehler (auf Trainingsdaten oft Overfitting-Alarm!).</li>
<li><strong>R² = 0,70:</strong> 70 % der Varianz gegenüber dem bloßen Durchschnitt erklärt.</li>
<li><strong>R² = 0,00:</strong> Nicht genauer als der Mittelwert ȳ.</li>
<li><strong>R² &lt; 0 (auf Testdaten):</strong> Schlechter als immer nur den Durchschnitt ȳ zu raten!</li>
</ul>
</div>
</div>

> **Merksatz:** $R^2$ beantwortet in einer Zahl: *Um wie viel Prozent haben wir den quadratischen Fehler der simplen Durchschnitts-Baseline geschlagen?*
<!-- notes -->
Studierende wundern sich oft, wenn sklearn `r2_score(y_test, y_pred)` plötzlich -0,35 ausgibt, weil das Wort „Quadrat“ in R² nach „immer positiv“ klingt. An der Formel zeigen: Auf Testdaten kann der Zähler größer werden als der Nenner; das heißt schlicht: Hätten Sie lieber immer nur den Mittelwert geraten!
:::

:::slides-only{layout="section" minutes="0.5"}
# Gradient Descent
## Der universelle Motor des maschinellen Lernens
:::

### Im Nebel ins Tal: Wie Gradient Descent das Fehlerminimum findet

Sobald wir eine Verlustfunktion wie $\mathcal{L}(w, b) = \text{MSE}(w, b)$ festgelegt haben, verwandelt sich „Lernen“ in eine klare Optimierungsaufgabe: *Finde diejenigen Gewichte $(w^*, b^*)$, bei denen die Verlustlandschaft ihren tiefsten Punkt annimmt.* Für eine einfache lineare Regression existiert zwar eine direkte geschlossene Matrixformel (wir leiten sie weiter unten nach der Regularisierung in *Vertiefung 1* her), doch bei Millionen Merkmalen, robusten Verlustfunktionen oder tiefen neuronalen Netzen mit Milliarden Gewichten versagt jede direkte Formel.

Deshalb nutzt das moderne Machine Learning ein iteratives Abstiegsverfahren, dessen Grundidee **Augustin-Louis Cauchy** bereits 1847 zur Lösung astronomischer Gleichungssysteme vorschlug [@cauchy1847gradient]: den **Gradientenabstieg (*Gradient Descent*)**. Stellen Sie sich vor, Sie stehen bei dichtem Nebel an einem Berghang und möchten zum tiefsten Punkt im Tal absteigen, obwohl Sie nur den Boden unmittelbar unter Ihren Schuhen sehen (Abbildung 6):
1. Sie ertasten mit dem Fuß, in welche Richtung der Hang am **steilsten bergauf** steigt. Mathematisch ist genau diese Richtung der steilsten Zunahme der **Gradient** $\nabla \mathcal{L}$ (bei einem einzelnen Gewicht schlicht die Ableitung bzw. Tangentensteigung $\frac{\partial \mathcal{L}}{\partial w}$).
2. Sie gehen einen kontrollierten Schritt in die **exakt entgegengesetzte Richtung** (daher das Minuszeichen!), also bergab:
   $$w_{\text{neu}} = w_{\text{alt}} - \eta \cdot \frac{\partial \mathcal{L}}{\partial w}, \qquad b_{\text{neu}} = b_{\text{alt}} - \eta \cdot \frac{\partial \mathcal{L}}{\partial b}$$
3. Am neuen Standort prüfen Sie erneut das Gefälle. Da eine MSE-Parabel zum Talboden hin immer flacher wird, schrumpft die Ableitung $\frac{\partial \mathcal{L}}{\partial w}$ nahe dem Minimum von selbst gegen null: Die Schritte werden automatisch kleiner, bis das Verfahren im Tal zur Ruhe kommt.

Auf riesigen Datensätzen mit Millionen Zeilen wäre es viel zu aufwendig, für jeden einzelnen kleinen Schritt erst die Fehler über sämtliche Millionen Datenpunkte zu mitteln (*Batch Gradient Descent*). Aufbauend auf der stochastischen Approximation von **Herbert Robbins und Sutton Monro (1951)** [@robbins1951stochastic] schätzt man den Gradienten in der Praxis stattdessen auf kleinen zufälligen Datenpaketen (*Mini-Batches* von z. B. 32 oder 256 Zeilen): Dieses **Stochastic bzw. Mini-Batch Gradient Descent (SGD)** macht pro Sekunde tausendfach mehr schnelle Updates und skaliert mühelos auf beliebige Datenmengen. Ein vollständiger Durchlauf durch sämtliche Trainingspakete heißt dabei eine **Epoche (*Epoch*)**.

:::slides-and-book{minutes="3" subtitle="Optimierungsprinzip" title="Gradient Descent: Schrittweise ins Minimum"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/diagrams/04-gradient-descent-vorzeichen.drawio.svg" alt="Fehlerparabel L(w) mit Tangentensteigungen: Links vom Talboden ist die Steigung negativ und der Schritt führt nach rechts; rechts vom Talboden ist die Steigung positiv und der Schritt führt nach links; direkt im Talboden w* ist die Steigung null" style="max-height:218px;width:auto;" />
<span style="font-size:0.73rem;line-height:1.22;"><strong>Abbildung 6:</strong> Das Vorzeichen der Tangentensteigung weist von beiden Seiten automatisch zum Talboden w* [@cauchy1847gradient].</span>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Update-Regel (Cauchy [@cauchy1847gradient])</strong>
<ul>
<li>w<sub>neu</sub> = w<sub>alt</sub> − η · (∂L / ∂w)</li>
<li><strong>Links vom Tal:</strong> Steigung &lt; 0 → −η · (−) schiebt w nach <strong>rechts</strong>.</li>
<li><strong>Rechts vom Tal:</strong> Steigung &gt; 0 → −η · (+) schiebt w nach <strong>links</strong>.</li>
<li><strong>Im Talboden:</strong> Steigung = 0 → Gewicht stoppt von selbst.</li>
</ul>
</div>
<div class="ml-card">
<strong>Große Datenmengen (Robbins &amp; Monro [@robbins1951stochastic])</strong>
<p><strong>Mini-Batch SGD</strong> schätzt die Steigung schnell auf kleinen Paketen (z. B. 64 Zeilen); 1 voller Durchlauf = <strong>1 Epoche</strong>.</p>
</div>
</div>
</div>

> **Kernidee:** Die Steigung zeigt, in welcher Richtung der Fehler kleiner wird; die Lernrate $\eta$ steuert, wie stark das Gewicht für die nächste Iteration angepaßt wird. So wandert es Schritt für Schritt bergab bis zum tiefsten Punkt des Tals (Fehlerminimum).
<!-- notes -->
An der Grafik links das Vorzeichen direkt ablesen lassen: Links vom Tal fällt die Kurve nach rechts ab (negative Steigung), Minus mal Minus ergibt Plus, wir gehen nach rechts. Rechts vom Tal steigt die Kurve an (positive Steigung), das Minuszeichen in der Formel schickt uns zurück nach links.
:::

### Der wichtigste Hyperparameter beim Training: Die Lernrate $\eta$

In der Update-Regel bestimmt der Hyperparameter **$\eta$ (griechisch *Eta*, *Learning Rate* / Lernrate)** die Schrittgröße jedes Updates. Abbildung 7 zeigt die drei charakteristischen Verhaltensmuster, denen Sie später auch in jedem Deep-Learning-Training begegnen:
- **$\eta$ viel zu klein (links):** Jeder Schritt verändert $w$ nur minimal. Der Verlust sinkt zwar monoton, doch das Training kriecht im Schneckentempo voran, verbraucht unnötig Rechenzeit und bleibt bei begrenzter Epochenzahl weit vor dem Talboden stecken (oder verfängt sich in nicht-konvexen Landschaften tiefer Netze in flachen Nebenmulden).
- **$\eta$ gut gewählt (Mitte):** Die ersten Schritte am steilen Hang sind kräftig; je flacher die Parabel zum Boden hin wird, desto feiner werden die Schritte, bis das globale Minimum $w^*$ in wenigen Iterationen präzise erreicht wird.
- **$\eta$ zu groß (rechts):** Der Sprung ist so weit, daß er über den Talboden hinweg auf die **gegenüberliegende, noch höher gelegene Parabelwand** schießt (*Overshooting*). Dort ist die Steigung noch steiler als zuvor, weshalb der nächste Sprung in Gegenrichtung noch weiter nach oben katapultiert: Der Verlust schaukelt sich im Zickzack auf und explodiert bis `NaN` (**Divergenz**).

:::slides-and-book{minutes="3" subtitle="Schrittweitensteuerung" title="Die Rolle der Lernrate η: Kriechtempo, Konvergenz oder Explosion"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/04-gradient-descent-lernrate.drawio.svg" alt="Dreigeteiltes Diagramm derselben Verlustparabel L(w) für drei Lernraten: Links bei zu kleiner Lernrate viele winzige Schritte am linken Hang weit oberhalb des Minimums; in der Mitte bei optimaler Lernrate zügiger, glatter Abstieg in vier Schritten direkt in das globale Minimum w-Stern; rechts bei zu großer Lernrate zickzackförmiges Überspringen von einer Parabelwand zur gegenüberliegenden höheren Wand mit Divergenz nach oben" />
<span class="ml-caption">Abbildung 7: Auswirkung der Lernrate <em>η</em> auf den Gradientenabstieg entlang derselben Verlustparabel <em>L</em>(<em>w</em>) nach dem Abstiegsprinzip von Cauchy [@cauchy1847gradient].</span>
</div>

> **Praxisdiagnose:** Steigt Ihr Trainingsverlust nach den ersten Schritten plötzlich steil an oder springt auf `NaN`, ist fast immer die **Lernrate $\eta$ zu groß** (oder ein unskaliertes Merkmal erzeugt extrem steile Gradienten)!
<!-- notes -->
Rechts das rote Zickzack-Bild hervorheben: Das ist kein theoretischer Sonderfall, sondern der häufigste Trainingsfehler in der Praxis. Direkt auf der nächsten Folie können wir im Live-Simulator η > 1,00 schieben und genau diese Explosion live beobachten!
:::

Im folgenden interaktiven **Gradient-Descent-Simulator** können Sie die Lernrate $\eta$ stufenlos von 0,00 bis 1,10 regeln, Schritt für Schritt den Weg auf der Verlustkurve verfolgen und direkt per Checkbox prüfen, wie sich ein einzelner Ausreißer (das Luxus-Penthouse mit 98 m² für 3.450 €) bei **MSE** gegenüber **MAE** auswirkt:

:::marimo{title="Gradient-Descent-Simulator (Lernrate η & MSE vs. MAE)" source="/notebooks/marimo/04_gradient_descent.py" description="Steuern Sie die Lernrate η von 0,00 bis 1,10 (inkl. Stillstand bei 0,00 und Divergenz ab > 1,00), vergleichen Sie MSE und MAE und testen Sie die Wirkung eines einzelnen Ausreißers."}
:::

:::slides-only{minutes="2.5" subtitle="Live-Experiment · Optimierung"}
### Live-Demo: Lernrate $\eta$ & MSE vs. MAE im Gradientenabstieg
<iframe src="/marimo/04_gradient_descent/index.html?embed=slide" title="Interaktiver Gradient-Descent-Simulator für Lernrate eta sowie MSE gegen MAE bei Ausreißern" class="ml-demo-iframe"></iframe>

> **Live-Beobachtung:** Bei $\eta = 0{,}25$ fällt das Gewicht in wenigen Schritten ruhig ins Tal; ab $\eta > 1{,}00$ springt der Punkt im Zickzack über das Minimum hinaus. Aktivieren Sie zusätzlich den Ausreißer und schalten Sie von **MSE** auf **MAE** um!
<!-- notes -->
Im Hörsaal drei Klicks vormachen: 1) Preset Optimal (0,25) + 20 Schritte → sanfte Landung im Minimum. 2) Preset Explosion (1,07) + mehrfach Nächster Schritt → Zickzack-Divergenz. 3) Checkbox Ausreißer anhaken und MSE gegen MAE vergleichen!
:::

:::slides-only{layout="section" minutes="0.5"}
# Modelle im Vergleich
## Verrauschte Sinuskurve: Annäherung vs. Auswendiglernen
:::

### Interaktives Experiment & Modellvergleich an der verrauschten Sinuskurve

Was geschieht nun, wenn der wahre Zusammenhang in der Natur **keine Gerade**, sondern eine geschwungene Kurve ist? Untersuchen wir dazu ein klassisches kontrolliertes Experiment (direkt aus dem Begleit-Notebook dieser Vorlesung): Die wahre Gesetzmäßigkeit sei die glatte Sinuskurve $y = \sin(x)$ auf dem Intervall $x \in [0, 5]$. In der Realität kennen wir diese wahre Formel jedoch nicht, sondern beobachten nur **80 Trainingspunkte**, von denen jeder fünfte **bewußt künstlich durch spürbares Meßrauschen nach oben oder unten verschoben wurde**, damit ein flexibles Modell nicht einfach trivial die reine Sinus-Funktion ablesen kann, sondern wie auf echten Praxisdaten Signal von Störrauschen trennen muß.

Im folgenden interaktiven Experiment lassen Sie **fünf grundverschiedene Regressionsverfahren** (darunter auch die **Support Vector Regression, SVR**, mit einstellbarem $\varepsilon$-Toleranzschlauch!) auf exakt diese 80 verrauschten Trainingspunkte los. Achten Sie besonders auf die Kluft zwischen dem **Train-$R^2$** (gemessen auf den 80 verrauschten Punkten) und dem **wahren Test-$R^2$** (gemessen gegen die echte Kurve $\sin(x)$): Wählen Sie einmal *k-NN mit Abstandsgewichtung (1/Distanz)* oder ein ungebremstes *Polynom vom Grad $d = 12$ mit $\alpha = 0{,}00$*, und vergleichen Sie beide mit *Polynom Grad 4 + Ridge* sowie *SVR*!

:::marimo{title="Verrauschte Sinuskurve: Fünf Regressionsmodelle im Vergleich" source="/notebooks/marimo/04_regression_sinus_gradient.py" description="Vergleichen Sie Lineare Regression, Polynom + Ridge, k-NN, Entscheidungsbaum und Support Vector Regression (SVR mit ε-Toleranzschlauch) auf 80 verrauschten Sinuspunkten (Train-R² vs. wahres Test-R²)."}
:::

```python
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

models = {
    "Lineare Regression": LinearRegression(),
    "Polynom Grad 4 + Ridge": make_pipeline(StandardScaler(), PolynomialFeatures(4), Ridge(alpha=0.1)),
    "k-NN (1/Distanz)": KNeighborsRegressor(n_neighbors=5, weights="distance"),
    "Entscheidungsbaum": DecisionTreeRegressor(max_depth=5, random_state=0),
    "SVR (RBF-Kernel)": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=4.0, epsilon=0.10)),
}
```

In diesen wenigen `scikit-learn`-Zeilen folgen alle fünf Modellfamilien exakt derselben einheitlichen `.fit(X_tr, y_tr)`- und `.predict(X_test)`-Schnittstelle; beachten Sie, daß sowohl die Polynom-Regression mit Ridge als auch die kernelbasierte **Support Vector Regression (`SVR`)** zwingend einen vorgeschalteten `StandardScaler()` in einer `Pipeline` erhalten.

:::slides-only{minutes="3.5" subtitle="Live-Experiment · Modellvergleich"}
### Live-Demo: Fünf Regressionsverfahren an der verrauschten Sinuskurve
<iframe src="/marimo/04_regression_sinus_gradient/index.html?embed=slide" title="Interaktiver Vergleich von fünf Regressionsmodellen inklusive SVR auf der verrauschten Sinuskurve" class="ml-demo-iframe"></iframe>

> **Was Sie hier sehen:** Zu einfache Modelle verfehlen die Kurve (**Underfitting**), zu komplexe lernen zufälliges Rauschen (**Overfitting**), ausgewogene Modelle wie **Polynom + Ridge** oder **SVR** treffen das wahre Muster.
<!-- notes -->
Im Hörsaal der Reihe nach durchschalten: 1. Lineare Regression (Gerade, Underfitting, Test-R² = 0,62) → 2. Polynom d=4, α=0,10 (glatt, Test-R² = 0,98!) → 3. k-NN distance (Zacken durch jeden Rauschpunkt: Train-R² = 1,00, aber Test-R² sinkt auf 0,91!) → 4. Entscheidungsbaum (Treppenstufen) → 5. SVR mit ±ε-Toleranzschlauch (ignoriert Rauschen glatt, Test-R² = 0,99!).
:::

Halten wir den direkten Vierervergleich auch statisch fest (Abbildung 8) und besprechen das Funktionsprinzip sowie die Stärken und Schwächen jeder Modellfamilie im Detail:

1. **Lineare Regression (*Ordinary Least Squares*, oben links):** Legt eine einzige Gerade $\hat{y} = w x + b$ durch die Punktwolke. Weil eine Gerade keine Welle abbilden kann, liegt hier klassisches **Underfitting (*Unteranpassung*, hohe Verzerrung / *Bias*)** vor: Sowohl das Trainings-$R^2$ (0,43) als auch das wahre Test-$R^2$ (0,62) bleiben schwach.
   - *Vorteile:* Extrem schnell, stabil, benötigt wenig Daten und liefert direkt interpretierbare Steigungsgewichte.
   - *Nachteile:* Blind für gekrümmte Verläufe und Schwellenwerte, solange Sie keine nichtlinearen Merkmale konstruieren.
2. **Polynom-Regression mit Ridge-Bremse (oben rechts):** Trickreich genug, bleibt dieses Modell im Kern **weiterhin eine lineare Regression**! Wir erweitern lediglich die Eingabespalte $x$ vorab um ihre Potenzen $x^2, x^3, x^4$ und lernen $\hat{y} = w_1 x + w_2 x^2 + w_3 x^3 + w_4 x^4 + b$ (*linear in den Gewichten $w_j$*, aber gekrümmt in $x$!). Mit Grad $d = 4$ und leichter Ridge-Regularisierung ignoriert die grüne Kurve die 16 Rauschausreißer souverän: Ihr Trainings-$R^2$ beträgt bescheidene 0,78 (weil die 16 Rauschpunkte eben *nicht* getroffen werden!), ihr **wahres Test-$R^2$ auf $\sin(x)$ erreicht jedoch 0,98**.
   - *Vorteile:* Erfaßt glatte Krümmungen mit denselben schnellen Gleichungslösern wie die lineare Regression.
   - *Nachteile:* Hohe Polynomgrade schwingen ohne Regularisierung an Rändern extrem über; bei vielen Eingabemerkmalen explodiert die Anzahl aller Kombinationsterme rasch.
3. **k-Nächste-Nachbarn-Regressor (*k-NN Regressor*, Cover & Hart [@cover1967knn], unten links):** Dieses nichtparametrische Verfahren lernt überhaupt keine Formelgleichung, sondern speichert alle Trainingspunkte. Für eine neue Anfrage $x$ sucht es die $k$ nächstgelegenen Trainingspunkte (ganz über die Distanzlogik aus [Vorlesung 03](/03-unueberwachtes-lernen/)!) und mittelt deren $y$-Werte. Gewichtet man alle $k$ Nachbarn gleich (`weights="uniform"`), entsteht eine geglättete Kurve. Gewichtet man jedoch mit dem Kehrwert des Abstands (`weights="distance"`), erhält an jeder Trainingsstelle der Punkt selbst wegen Abstand 0 unendliches Gewicht: Die rote Kurve reißt scharfe Zacken zu jedem einzelnen Rauschpunkt, meldet ein scheinbar perfektes **Train-$R^2 = 1{,}00$** und verliert auf der wahren Sinuskurve an Genauigkeit (Test-$R^2 = 0{,}91$). Das ist die **In-Sample-Evaluationsfalle** in Reinform!
   - *Vorteile:* Keinerlei Annahme über die Kurvenform nötig; lokal sofort anpassungsfähig.
   - *Nachteile:* Zwingend auf **Merkmalsskalierung** angewiesen, langsam bei großen Datenmengen, anfällig in hohen Dimensionen (*Fluch der Dimensionalität*: mit jeder weiteren Merkmalsdimension wächst das Raumvolumen exponentiell, so daß selbst die nächsten Nachbarn weit entfernt liegen und Abstände kaum noch trennscharf sind) und unfähig, Trends über den Rand der Trainingsdaten hinaus fortzuschreiben (keine Extrapolation).
4. **Entscheidungsbaum-Regressor (*Decision Tree Regressor*, CART nach Breiman et al. [@breiman1984cart], unten rechts):** Zerschneidet die $x$-Achse durch *Wenn-Dann*-Schwellenwerte (z. B. `x <= 2.35`) in Teilbereiche und sagt innerhalb jedes Blatts konstant den Durchschnittswert voraus, wodurch eine charakteristische **Treppenfunktion** entsteht. Ab Tiefe `max_depth = 5` legt der Baum eigene schmale Stufen für einzelne Rauschausreißer an (Train-$R^2 = 0{,}95$, aber das wahre Test-$R^2$ stürzt auf 0,74 ab).
   - *Vorteile:* Benötigt **keine Skalierung**, erfaßt abrupte Sprünge sowie Wechselwirkungen zwischen Merkmalen automatisch und bildet in [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/) das Fundament mächtiger Baum-Ensembles (*Random Forest*, *Gradient Boosting*).
   - *Nachteile:* Ein einzelner tiefer Baum überpaßt extrem leicht (*hohe Varianz*), erzeugt unglatte Treppenstufen und kann außerhalb des beobachteten Wertebereichs ebenfalls nur flach den letzten Randwert fortschreiben.

:::slides-and-book{minutes="3.5" subtitle="Modellvergleich anhand einer modifizierten Sinus-Kurve" title="Vier Regressionsverfahren im Vergleich"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/04-sinus-modellvergleich.png" alt="Vierer-Panel auf denselben 80 verrauschten Trainingspunkten von sin(x): 1. Lineare Regression als starre Gerade (Train-R2 0,43, wahres Test-R2 0,62, Underfitting); 2. Polynom Grad 4 mit Ridge als glatte Sinusanpassung (Train-R2 0,78, wahres Test-R2 0,98, optimal); 3. k-NN mit k=5 und distance-Gewichtung mit scharfen Zacken durch jeden Rauschpunkt (Train-R2 1,00, wahres Test-R2 0,91, In-Sample-Falle); 4. Entscheidungsbaum max_depth=5 als gezackte Treppenkurve (Train-R2 0,95, wahres Test-R2 0,74)" />
<span class="ml-caption">Abbildung 8: Derselbe Datensatz aus 80 verrauschten Punkten, vier Regressionsmodelle. Nicht das höchste Trainings-<em>R</em><sup>2</sup> (1,00 unten links) gewinnt, sondern das Modell, das Signal behält und Rauschen ignoriert (0,98 oben rechts) [@james2023islp; @domingos2012].</span>
</div>

> **Schlüsselerkenntnis (Kernthese des Kurses):** Auf verrauschten Daten *darf* ein gutes Modell gar kein Train-$R^2 = 1{,}00$ erreichen; wer 100 % der Trainingspunkte exakt trifft, hat das Zufallsrauschen mitgelernt!
<!-- notes -->
Dieses Viererbild löst bei Studierenden oft den größten Aha-Moment der ersten Kurshälfte aus: Im Original-Notebook ohne Test-Split sah k-NN(distance) mit R² = 1,00 wie der klare Sieger aus. Erst der Vergleich mit der wahren Funktion sin(x) entlarvt die Zacken als auswendig gelernte Meßfehler!
:::

:::slides-only{minutes="3.5" subtitle="Methodenkompaß · Prinzip, Stärken & Schwächen"}
### Regressionsverfahren im Überblick
<div class="ml-cols-compact">
<div class="ml-card">
<strong>1. Lineare Regression (OLS)</strong><br />
<em>Globale Gerade / Hyperebene durch Kleinste Quadrate.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Schnell, stabil, direkt interpretierbare Gewichte.</li>
<li class="ml-pm-minus">Underfitting bei gekrümmten Zusammenhängen.</li>
</ul>
</div>
<div class="ml-card">
<strong>2. Polynom-Regression (+ Ridge/Lasso)</strong><br />
<em>Lineares Modell auf Potenzmerkmalen x, x², …, x<sup>d</sup>.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Modelliert glatte Kurven sehr präzise.</li>
<li class="ml-pm-minus">Ohne Strafterm starkes Überschwingen bei hohem Grad.</li>
</ul>
</div>
<div class="ml-card">
<strong>3. k-NN-Regressor (Nachbarschaft [@cover1967knn])</strong><br />
<em>Mittelt die y-Werte der k nächsten Trainingspunkte.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Keine Funktionsform nötig, lokal flexibel.</li>
<li class="ml-pm-minus">Skalierungspflicht, langsam bei großem n, Fluch der Dimensionalität, keine Extrapolation.</li>
</ul>
</div>
<div class="ml-card">
<strong>4. Entscheidungsbaum-Regressor [@breiman1984cart]</strong><br />
<em>Teilt den Raum per Wenn-Dann-Schwellen in Stufenblätter.</em>
<ul class="ml-pm-list">
<li class="ml-pm-plus">Keine Skalierung nötig, erfaßt Sprünge &amp; Interaktionen.</li>
<li class="ml-pm-minus">Eckige Treppenstufen; tiefe Einzelbäume überpassen stark (→ Ensembles VL 05!).</li>
</ul>
</div>
</div>

> **Auswahlregel:** Starten Sie bei Tabellendaten immer mit **Linearer Regression / Ridge** als transparenter Referenz, bevor Sie nichtlineare Verfahren oder Baum-Ensembles (VL 05) dagegensetzen!
<!-- notes -->
Die vier Boxen geben Studierenden einen klaren Werkzeugkasten an die Hand: Jedes Verfahren hat eine geometrische „Handschrift“: Gerade, glatter Bogen, lokaler Nachbarschaftsschnitt oder Treppenstufe.
:::

Über diese vier Grundfamilien hinaus begegnen Ihnen in `scikit-learn` und in der Unternehmenspraxis noch vier wichtige Erweiterungen für Regressionsaufgaben:
- **Support Vector Regression (SVR, eingeführt von Harris Drucker, Vladimir Vapnik et al., 1997 [@drucker1997svr]):** Statt jeden kleinsten Abstand zu bestrafen, legt SVR einen fehlertoleranten Schlauch der Breite $\varepsilon$ um die Kurve (*$\varepsilon$-insensitive Tube*): Punkte innerhalb des Schlauchs erzeugen gar keinen Fehler; Punkte außerhalb werden nur linear bestraft. Über den sogenannten *Kernel-Trick* (z. B. `SVR(kernel="rbf")`) bildet SVR auch glatte gekrümmte Zusammenhänge wie unsere Sinuskurve sehr präzise und ausreißerrobust ab, benötigt allerdings Merkmalsskalierung und skaliert ab einigen zehntausend Zeilen langsamer als lineare oder baumbasierte Modelle.
- **Baum-Ensembles (*Random Forest Regressor* & *Gradient Boosting* wie `XGBoost`, `LightGBM`, `HistGradientBoostingRegressor`):** Kombinieren hunderte Entscheidungsbäume so, daß die eckigen Treppenstufen und das Overfitting des Einzelbaums verschwinden; heute der Genauigkeits-Goldstandard auf großen Tabellen ([Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/)).
- **Elastic Net & Robuste Regression (`HuberRegressor`):** **Elastic Net** (Zou & Hastie [@zou2005elasticnet]) verbindet Ridge- und Lasso-Strafe; der **`HuberRegressor`** (basierend auf der robusten Verlustfunktion von Peter J. Huber [@huber1964robust]) behandelt kleine Abweichungen quadratisch wie MSE und große Ausreißer ab einer Schwelle linear wie MAE.
- **Neuronale Netze (*Multi-Layer Perceptrons*, MLP) & Gauß-Prozesse:** Tiefe Netze ([Vorlesung 07](/07-neuronale-netze/)) spielen ihre Stärke bei riesigen Datenmengen sowie Bildern, Audio und Text aus, während *Gaussian Process Regressors* auf kleineren naturwissenschaftlichen Datensätzen zu jedem Schätzwert gleich ein kalibriertes Unsicherheitsintervall mitliefern.

:::slides-only{layout="section" minutes="0.5"}
# Multiple Regression & Regularisierung
## Viele Merkmale bändigen mit Skalierung, Ridge & Lasso
:::

### Multiple Regression, Skalierung, Kategorien und Interpretationsfallen

In realen Anwendungen hängt ein Wohnungspreis natürlich nicht nur von der Quadratmeterzahl ab, sondern gleichzeitig von Baujahr, Zimmerzahl, Einkommensniveau des Viertels und geographischer Lage. Bei $p$ Eingabemerkmalen wird aus der Geraden die **multiple lineare Regression** (geometrisch eine flache Hyperebene im $p$-dimensionalen Raum) [@james2023islp]:

$$\hat{y}_i = w_1 x_{i,1} + w_2 x_{i,2} + \dots + w_p x_{i,p} + b$$

Damit Sie dieses Modell fehlerfrei trainieren und deuten, müssen Sie vier praktische Punkte beachten:
1. **Warum Merkmalsskalierung (`StandardScaler`) auch hier wichtig ist:** Für die exakte Matrixlösung einer unregularisierten linearen Regression ändert eine Umskalierung von Kilometern in Meter die Vorhersagen zwar nicht. Sobald Sie jedoch mit **Gradient Descent** trainieren oder **Regularisierung (Ridge/Lasso)** einsetzen, ist die Standardisierung auf Mittelwert 0 und Standardabweichung 1 Pflicht! Ohne Skalierung formen Merkmale mit völlig verschiedenen Zahlenbereichen (z. B. Wohnfläche 20–150 neben Jahreseinkommen 15.000–120.000) eine extrem langgezogene, schmale Verlustschlucht: Gradient Descent prallt dann im Zickzack zwischen den steilen Schluchtwänden hin und her, und ein einheitlicher Straffaktor $\alpha$ würde die Gewichte völlig unfair bestrafen. Zudem macht erst die Standardisierung die Größe der gelernten Gewichte $\lvert w_j \rvert$ zwischen verschiedenen Merkmalen vergleichbar (*Einfluß pro $+1$ Standardabweichung*). *(Goldene Regel gegen Data Leakage: `scaler.fit_transform(X_train)`, aber auf den Testdaten ausschließlich `scaler.transform(X_test)`!)*
2. **Kategoriale Merkmale sinnvoll aufbereiten (*Merging*, *Ordinal-* & *One-Hot-Encoding*):** Regressionsgleichungen können nicht direkt mit Textwerten wie `"Altbau"`, `"Neubau"` oder 80 verschiedenen Postleitzahl-Bezirken multiplizieren. Bevor man eine Textspalte blind umwandelt, lohnt sich oft das **Zusammenfassen (*Merging / Grouping*) seltener Ausprägungen** zu fachlichen Oberkategorien oder einer Sammelgruppe `"Sonstige"`, damit keine dutzenden fast leeren Spalten entstehen. Besitzen Kategorien eine natürliche Rangfolge (z. B. `"unsaniert" < "teilsaniert" < "kernsaniert"`), genügt eine einzige geordnete Zahlenspalte (0, 1, 2; *Ordinal Encoding*). Für ungeordnete Kategorien ohne Rangfolge (z. B. `"München"`, `"Hamburg"`, `"Köln"`) legt das **One-Hot-Encoding** je Kategorie eine eigene 0/1-Indikatorspalte an (*Dummy-Variablen*), wobei bei unregularisierter linearer Regression eine Referenzkategorie weggelassen wird (`drop="first"`), um redundante Spaltenabhängigkeit zu vermeiden *(moderne Baum-Ensembles in Vorlesung 05 können kategoriale Spalten oft sogar direkt ohne Aufblähung verarbeiten)*.
3. **Die *ceteris-paribus*-Deutung und Multikollinearität:** Ein Gewicht $w_j$ bedeutet in der multiplen Regression: *„Um wie viel ändert sich $\hat{y}$, wenn Merkmal $x_j$ um eine Einheit steigt **und alle übrigen im Modell enthaltenen Merkmale konstant gehalten werden** (ceteris paribus)?“* Genau hier entstehen unerwartete Vorzeichenwechsel, wenn zwei Merkmale fast dasselbe messen (**Multikollinearität**, z. B. *Gesamtzimmerzahl* und *Schlafzimmerzahl*): Hält man die Wohnfläche und die Gesamtzimmerzahl rechnerisch fest und erhöht *nur* die Schlafzimmerzahl, bedeutet das kleinere, stärker zerstückelte Räume, weshalb das eine Gewicht plötzlich negativ und das andere positiv ausschlagen kann! Stark korrelierte Merkmale destabilisieren unregularisierte OLS-Gewichte erheblich [@hoerl1970ridge].
4. **Regressionsgewichte beweisen keine Kausalität:** Wie schon in [Vorlesung 02](/02-grundlagen-data-science/) gilt: Wenn ein Modell aus der Anzahl der Feuerwehreinsätze oder Kaffeemaschinen in einem Bürogebäude den Umsatz vorhersagt, beschreibt $w_j$ einen **statistischen Vorhersagezusammenhang** innerhalb der beobachteten Daten, aber keinen kausalen Hebel (der Kauf weiterer Kaffeemaschinen verdoppelt nicht den Firmenumsatz).

:::slides-only{minutes="3" subtitle="Praxisregeln Multiple Regression"}
### Multiple Regression: Skalierung & Deutungsfallen
<div class="ml-cols">
<div class="ml-card">
<strong>Skalierung &amp; Kategorien für ŷ = w₁x₁ + … + wₚxₚ + b</strong>
<ul>
<li><strong>StandardScaler ist Pflicht</strong> vor Gradient Descent &amp; Regularisierung: Ohne Skalierung entstehen enge Zickzack-Schluchten, und Merkmale mit kleinen Zahlen bekämen riesige Gewichte w<sub>j</sub>, die Ridge/Lasso unverhältnismäßig hart drücken würden!</li>
<li><strong>Anti-Leakage:</strong> <code>fit_transform</code> nur auf <code>X_train</code>, <code>transform</code> auf <code>X_test</code>.</li>
<li><strong>Kategorien:</strong> Seltene Werte erst zusammenfassen (<em>Merging</em>), Rangfolgen ordinal, ungeordnete per <strong>One-Hot-Encoding</strong> (0/1) kodieren.</li>
</ul>
</div>
<div class="ml-card">
<strong>Zwei Deutungsfallen bei den Gewichten w<sub>j</sub> [@james2023islp]</strong>
<ul>
<li><strong>Multikollinearität (ceteris paribus!):</strong> Korrelieren zwei Spalten eng (z. B. Fläche &amp; Zimmerzahl), schaukeln sich ihre Vorzeichen gegenseitig auf.</li>
<li><strong>Korrelation ≠ Kausalität:</strong> Ein großes Gewicht w<sub>j</sub> hilft bei der Prognose, beweist aber keinen ursächlichen Stellhebel in der Realität.</li>
</ul>
</div>
</div>

> **Merksatz:** Standardisierte Gewichte zeigen, wie stark das Modell ein Merkmal *im Verbund mit den anderen Spalten* zur Vorhersage nutzt, nicht was bei einem Eingriff ursächlich passiert.
<!-- notes -->
Das Beispiel Fläche vs. Zimmerzahl unbedingt kurz durchspielen: Allein betrachtet steigt der Hauspreis mit der Zimmerzahl (+). Steckt aber gleichzeitig die Wohnfläche im Modell, heißt „mehr Zimmer bei gleicher Fläche“ plötzlich: winzige Kammern (−)! Wer ceteris paribus nicht kennt, hält das Modell fälschlich für kaputt.
:::

### Von Overfitting zur Komplexitätsbremse: Ridge ($L_2$) & Lasso ($L_1$)

Kehren wir mit unserem erweiterten Werkzeugkasten noch einmal zu **Abbildung 3** (Underfit, Optimal, Overfit) zurück [@domingos2012; @james2023islp]: Im rechten Panel von Abbildung 3 besitzt das Modell im Verhältnis zur Anzahl der Trainingspunkte **zu viele ungebremste Freiheitsgrade** (etwa zwölf frei drehbare Polynomgewichte $w_1 \dots w_{12}$ für ein Dutzend Datenpunkte). Wie ein biegsamer Draht windet sich die Kurve mit riesigen, gegeneinander arbeitenden Gewichten ($w_3 = +48.000$, $w_4 = -47.995$) exakt durch jeden einzelnen Zufallspunkt der Trainingsdaten: Das Trainings-$R^2$ klettert auf 1,00, doch auf neuen Testpunkten und an den Rändern bricht die Vorhersage Richtung Baseline (oder sogar darunter, $R^2 < 0$) ein.

Genau diese Beobachtung, daß wild überschwingende Polynome oder kollineare Merkmale fast immer an **unnatürlich aufgeblähten Gewichten $w_j$** erkennbar sind, führt zu einer der elegantesten Ideen der Statistik und des Machine Learning: der **Regularisierung (*Regularization*)**. Statt die Polynomterme von Hand wegzuwerfen, ergänzen wir die Verlustfunktion $\text{MSE}$ einfach um einen **Strafterm für große Gewichte** *(wobei der Achsenabschnitt $b$ niemals bestraft wird, damit die Kurve frei auf der $y$-Achse verschoben werden kann)*:

1. **Ridge-Regression ($L_2$-Regularisierung, eingeführt von Arthur E. Hoerl und Robert W. Kennard, 1970 [@hoerl1970ridge]):**
   $$\mathcal{L}_{\text{Ridge}}(w, b) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} w_j^2$$
   Ridge addiert die Summe der **quadrierten Gewichte** mal dem Hyperparameter $\alpha \ge 0$. Bei $\alpha = 0$ erhalten wir die gewöhnliche lineare Regression; je größer $\alpha$, desto stärker zieht Ridge alle Gewichte gleichmäßig Richtung null (**Schrumpfung / *Shrinkage***) und entwaffnet so auch stark korrelierte Merkmale, läßt aber in der Regel alle Merkmale mit kleinen Werten $\neq 0$ im Modell. *(In Deep Learning und PyTorch begegnet Ihnen exakt dieselbe $L_2$-Bremse ab [Vorlesung 07](/07-neuronale-netze/) unter dem Namen **Weight Decay**!)*
2. **Lasso-Regression ($L_1$-Regularisierung, *Least Absolute Shrinkage and Selection Operator*, eingeführt von Robert Tibshirani, 1996 [@tibshirani1996lasso]):**
   $$\mathcal{L}_{\text{Lasso}}(w, b) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \alpha \sum_{j=1}^{p} \lvert w_j \rvert$$
   Ersetzt man das Quadrat durch den **Absolutbetrag $\lvert w_j \rvert$**, geschieht etwas Bemerkenswertes: Lasso schrumpft unwichtige oder redundante Gewichte nicht nur auf 0,003, sondern setzt sie **exakt auf 0**. Damit führt Lasso während des Trainings vollautomatisch eine **Merkmalsauswahl (*Feature Selection*)** durch und liefert schlanke, leicht lesbare Modelle (*Sparsity*).

Abbildung 9 zeigt diesen Unterschied an einem Polynom vom **Grad 12** auf nur 28 verrauschten Sinuspunkten. Ohne Strafe ($\alpha = 0$, rot gestrichelt) schwingt das Polynom zwölften Grades an den Rändern heftig aus. Sowohl Ridge (blau) als auch Lasso (grün) bändigen dieselben zwölf Polynomterme zu einer ruhigen, glatten Kurve, gehen dabei aber völlig unterschiedlich vor (rechtes Balkendiagramm). Ridge verteilt die Vorhersage gleichmäßig auf kleine gedämpfte Gewichte über alle Potenzen $x^1 \dots x^{12}$; **Lasso setzt dagegen 11 der 12 Gewichte exakt auf null** und drückt fast die gesamte Kurve sparsam über den kubischen Term $x^3$ aus!

:::slides-and-book{minutes="3.5" subtitle="Regularisierung gegen Overfitting" title="Ridge schrumpft, Lasso selektiert"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/04-ridge-vs-lasso.png" alt="Zweiteilige Grafik zu einem Polynom vom Grad 12 auf 28 verrauschten Sinuspunkten: Links schwingt das unregularisierte Polynom Grad 12 (rot gestrichelt) stark über, während Ridge (blau) und Lasso (grün) glatt nahe der wahren Funktion sin(x) verlaufen; rechts zeigt das Balkendiagramm der standardisierten Gewichte w1 bis w12, daß Ridge alle zwölf Gewichte klein hält, während Lasso elf von zwölf Gewichten exakt auf null setzt und nur x hoch 3 behält" />
<span class="ml-caption">Abbildung 9: Ein Polynom 12. Grades ohne Strafe überpaßt sofort (links); Ridge [@hoerl1970ridge] dämpft sämtliche Gewichte flach ab, während Lasso [@tibshirani1996lasso] 11 von 12 Termen exakt auf null ausschaltet (rechts).</span>
</div>

> **Faustregel für die Praxis:** Nutzen Sie **Ridge ($L_2$)** als robusten Standard, wenn viele Merkmale gemeinsam kleine Beiträge leisten; nutzen Sie **Lasso ($L_1$)**, wenn Sie aus dutzenden Kandidaten automatisch die wenigen treibenden Merkmale herausfiltern möchten!
<!-- notes -->
Das rechte Balkendiagramm genau anschauen lassen: Beide Kurven links sehen ähnlich glatt aus, aber im Inneren hat Ridge 12 kleine Zahlen behalten, während Lasso aufgeräumt und 11 Spalten komplett gestrichen hat!
:::

In `scikit-learn` kombinieren Sie Skalierung, optionale Polynommerkmale und Regularisierung sauber in einer `Pipeline`, die garantiert, daß Mittelwerte und Standardabweichungen ausschließlich auf `X_train` berechnet werden:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso

ridge_pipe = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=10.0))
lasso_pipe = make_pipeline(StandardScaler(), Lasso(alpha=0.03))

ridge_pipe.fit(X_train, y_train)
test_r2 = ridge_pipe.score(X_test, y_test)
```

:::vertiefung{title="Vertiefung 1: Analytische Normalengleichung vs. partielle Ableitungen im Gradient Descent"}
Unter der **Designmatrix $X \in \mathbb{R}^{n \times (p+1)}$** versteht man schlicht die komplette Zahlentabelle aller Eingabemerkmale ($n$ Zeilen für die Beobachtungen, $p$ Spalten für die Merkmale), ergänzt um eine führende Spalte aus lauter Einsen ($x_{i,0} = 1$), damit der Achsenabschnitt $b$ bequem als erstes Gewicht $w_0$ im Parametervektor $w \in \mathbb{R}^{p+1}$ mitgeführt werden kann. Damit lautet der Vorhersagevektor kompakt $\hat{y} = X w$ und der MSE-Verlust:

$$\mathcal{L}(w) = \frac{1}{n} \lVert y - X w \rVert_2^2 = \frac{1}{n} (y - X w)^\top (y - X w)$$

**1. Der Gradient für Gradient Descent:** Leitet man $\mathcal{L}(w)$ nach dem Vektor $w$ ab, liefert die Kettenregel der Matrixanalysis unmittelbar die exakte Update-Richtung über alle Merkmale gleichzeitig:

$$\nabla_w \mathcal{L}(w) = -\frac{2}{n} X^\top (y - X w) = \frac{2}{n} X^\top (\hat{y} - y)$$

Für ein einzelnes Gewicht $w_j$ steht hier nichts anderes als $\frac{\partial \mathcal{L}}{\partial w_j} = \frac{2}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i) x_{i,j}$, also das Mittel aus *aktuellem Vorhersagefehler mal Eingabemerkmal*. Ein einzelner Gradientenschritt kostet damit nur $\mathcal{O}(n \cdot p)$ Rechenoperationen (und beim Mini-Batch der Größe $B$ sogar nur $\mathcal{O}(B \cdot p)$!).

**2. Die geschlossene Normalengleichung:** Setzt man den Gradienten für das globale Minimum direkt gleich null ($\nabla_w \mathcal{L}(w) = 0$), folgt $X^\top X w = X^\top y$. Ist $X^\top X$ invertierbar (kein Merkmal ist eine exakte Linearkombination anderer Spalten und $n > p$), erhält man die berühmte **Normalengleichung**:

$$\hat{w}_{\text{OLS}} = (X^\top X)^{-1} X^\top y, \qquad \hat{w}_{\text{Ridge}} = (X^\top X + n\alpha \tilde{I})^{-1} X^\top y, \quad \tilde{I} = \mathrm{diag}(0, 1, \dots, 1)$$

Der führende Null-Eintrag in $\tilde{I} = \mathrm{diag}(0, 1, \dots, 1)$ stellt sicher, daß der Achsenabschnitt $w_0 = b$ wie oben gefordert **nicht** mitbestraft wird *(Hinweis zur Praxis: `scikit-learn` minimiert in `Ridge(alpha=...)` intern die ungeteilte Quadratsumme $\sum (y_i - \hat{y}_i)^2 + \alpha \sum w_j^2$ ohne den Vorfaktor $\frac{1}{n}$, weshalb der Faktor $n$ in `scikit-learn` bereits im gewählten $\alpha$ steckt)*.

Beachten Sie an $\hat{w}_{\text{Ridge}}$ einen wichtigen algebraischen Nebeneffekt von Hoerl & Kennard [@hoerl1970ridge]: Selbst wenn die Merkmals-Teilmatrix wegen starker Multikollinearität oder $p > n$ singulär ist, macht die Addition von $n\alpha$ auf den Merkmals-Diagonaleinträgen das System für jedes $\alpha > 0$ regulär und numerisch stabil lösbar! Warum nutzen wir dann überhaupt Gradient Descent? Weil das Aufstellen und Lösen des $(p \times p)$-Systems $(X^\top X)$ einen Rechenaufwand von $\mathcal{O}(n p^2 + p^3)$ sowie $\mathcal{O}(p^2)$ Hauptspeicher erfordert: Für $p = 20$ Spalten (wie in unserer Case Study) löst `LinearRegression` das System in Millisekunden exakt; für $p = 1.000.000$ Merkmale oder nichtlineare neuronale Netze ist nur (Mini-Batch) Gradient Descent berechenbar.
:::

:::vertiefung{title="Vertiefung 2: Warum erzeugt Lasso (L₁) exakte Nullen, Ridge (L₂) aber nicht?"}
Man kann die Minimierung von $\text{MSE}(w) + \alpha \lVert w \rVert$ äquivalent als Nebenbedingungsproblem formulieren: *Minimiere den $\text{MSE}(w)$ unter einem festen Gewichtsbudget*, nämlich $w_1^2 + w_2^2 \le s$ bei **Ridge ($L_2$)** bzw. $\lvert w_1 \rvert + \lvert w_2 \rvert \le s$ bei **Lasso ($L_1$)** [@tibshirani1996lasso; @james2023islp]:
- **Geometrische Sicht:** Die Höhenlinien gleichen Fehlers $\text{MSE}(w) = \text{konst.}$ bilden im $(w_1, w_2)$-Raum konzentrische Ellipsen um das ungebremste OLS-Optimum $\hat{w}_{\text{OLS}}$. Das zulässige Ridge-Budget $w_1^2 + w_2^2 \le s$ ist eine **glatte Kreisscheibe**: Wenn sich die Fehlerellipsen vom OLS-Punkt aus aufblähen, berühren sie den runden Kreisrand fast sicher an einem beliebigen glatten Punkt mit $w_1 \neq 0$ und $w_2 \neq 0$. Das zulässige Lasso-Budget $\lvert w_1 \rvert + \lvert w_2 \rvert \le s$ ist dagegen eine **spitze Raute (Diamant)**, deren Ecken exakt auf den Koordinatenachsen liegen (also bei $(0, \pm s)$ und $(\pm s, 0)$). Trifft eine wachsende Fehlerellipse auf eine solche herausragende Spitze, ist eine der Koordinaten dort **exakt gleich null**!
- **Gradientensicht:** Die $L_2$-Strafe $\alpha w_j^2$ hat die Ableitung $2\alpha w_j$. Je näher ein Gewicht der Null kommt, desto schwächer wird die Rückstellkraft ($2\alpha \cdot 0{,}001 \approx 0$), so daß das Gewicht sanft abbremst, ohne die Null ganz zu erreichen. Die $L_1$-Strafe $\alpha \lvert w_j \rvert$ besitzt dagegen überall außerhalb der Null eine **konstante Rückstellkraft** $\pm \alpha$: Sobald der Erklärungsbeitrag eines schwachen Merkmals am MSE kleiner ist als die Schwelle $\alpha$, schiebt die konstante Kraft $\alpha$ das Gewicht kompromißlos bis exakt auf 0 und hält es dort fest (*Soft-Thresholding*). *(Kombiniert man in der Praxis beide Strafen $\alpha_1 \lVert w \rVert_1 + \alpha_2 \lVert w \rVert_2^2$, spricht man vom **Elastic Net** [@zou2005elasticnet], das Gruppen korrelierter Merkmale stabil gemeinsam auswählt.)*
:::

---

## Case Study

*Stufe 2: Durchgängige Praxis-Fallstudie auf Echtdaten*

:::slides-only{layout="section" minutes="0.5"}
# Case Study: California Housing
## Immobilienbewertung auf 20.640 kalifornischen Zensus-Bezirken
:::

### Ausgangslage: Die kalifornischen Immobiliendaten aus Vorlesung 01 modellieren

Erinnern Sie sich an die Kalifornien-Karte aus [Vorlesung 01](/01-einfuehrung-und-uebersicht/), an der wir den Grundunterschied zwischen starren *Wenn-Dann*-Regeln und maschinellem Lernen zum ersten Mal betrachtet haben (Abbildung 10)? An genau diesen Daten entwickeln wir nun Schritt für Schritt ein vollständiges Bewertungsmodell. Der klassische **California-Housing-Datensatz** von **R. Kelley Pace und Ronald P. Barry (1997)** [@pace1997california], erhoben aus der US-Volkszählung von 1990, umfaßt **20.640 Zensus-Blockgruppen** (*Districts*, typischerweise 600 bis 3.000 Einwohner) mit **acht numerischen Eingabemerkmalen**:
- `MedInc`: Mittleres Haushaltseinkommen im Bezirk (in 10.000 \$; ein Wert von 3,87 entspricht 38.700 \$ Jahreseinkommen).
- `HouseAge`: Mittleres Gebäudealter im Bezirk (in Jahren).
- `AveRooms` und `AveBedrms`: Durchschnittliche Anzahl aller Räume bzw. Schlafzimmer pro Haushalt.
- `Population` und `AveOccup`: Einwohnerzahl des Bezirks sowie durchschnittliche Haushaltsgröße (Bewohner pro Haushalt).
- `Latitude` und `Longitude`: Geographischer Breiten- und Längengrad des Bezirkszentrums.

Gesucht ist die stetige Zielgröße `MedHouseVal`: der **Median-Hauswert des Bezirks** (im Datensatz in 100.000 \$ gespeichert; wir rechnen alle Fehlermaße direkt in gut greifbare **US-Dollar** um). Vor jeder Analyse trennen wir strikt **80 % Trainingsbezirke ($n_{\text{Train}} = 16.512$)** von **20 % unberührten Testbezirken ($n_{\text{Test}} = 4.128$)** mit `random_state=42`.

Ein Blick auf die Trainingsdaten mit den EDA-Werkzeugen aus [Vorlesung 02](/02-grundlagen-data-science/) enthüllt sofort zwei reale Besonderheiten, die ein blindes `.fit(...)` übersehen würde:
1. **Extreme Verhältniszahl-Ausreißer in Urlaubsorten:** Einzelne Ferienhaus-Bezirke mit wenigen dauerhaft gemeldeten Haushalten weisen im Zensus rechnerisch über 140 Räume pro gemeldetem Haushalt (`AveRooms = 141,9`) oder über 1.200 Bewohner pro Sammelunterkunft (`AveOccup = 1.243,3`) auf. Würde man daraus ungebremst quadratische Polynomterme ($1.243^2 > 1{,}5\,\text{Mio.}$) bilden, würden solche Einzelpunkte jede Testprognose sprengen!
2. **Behördliche Deckelung der Zielgröße bei 500.000 \$:** Im Zensusfragebogen von 1990 wurden sämtliche Immobilienwerte oberhalb einer halben Million Dollar pauschal in der obersten Sammelkategorie 500.001 \$ abgeschnitten (*Right Censoring*). Allein **965 Bezirke** kleben exakt an dieser künstlichen Obergrenze, etwa in Beverly Hills, Santa Monica oder rund um die San Francisco Bay.

:::slides-and-book{minutes="3" subtitle="Praxis-Datensatz" title="Kalifornische Immobiliendaten (Pace & Barry, 1997)"}
<div class="ml-cols-wide ml-book-stack">
<div class="ml-img-card">
<img src="/figures/01-california-housing-karte.png" class="ml-book-tall" alt="Geographische Karte Kaliforniens mit den 20.640 Zensus-Bezirken: Punktgröße zeigt die Bevölkerungszahl, die viridis-Farbskala den Median-Hauswert mit deutlichen Preisspitzen entlang der Pazifikküste um San Francisco und Los Angeles" style="max-height:224px;width:auto;background:#ffffff;padding:4px;border-radius:6px;" />
<span style="font-size:0.74rem;line-height:1.22;"><strong>Abbildung 10:</strong> Übersicht Kalifornien – 20.640 Zensus-Bezirke (1990) [@pace1997california].</span>
</div>
<div class="ml-card">
<strong>Datensatz &amp; zwei EDA-Befunde vor dem Training (VL 02)</strong>
<ul>
<li><strong>Zielgröße y &amp; Split:</strong> Median-Hauswert in US-Dollar (16.512 Train / 4.128 Test).</li>
<li><strong>8 Merkmale X:</strong> Einkommen (<code>MedInc</code>), Hausalter, Räume, Schlafzimmer, Einwohner, Belegung, Lage (Lat/Lon).</li>
<li><strong>Ferienort-Ausreißer:</strong> Bis zu 142 Räume/Haushalt oder 1.243 Bewohner/Unterkunft.</li>
<li><strong>Fragebogen-Limit:</strong> Werte &gt; 500.000 &#36; wurden pauschal als 500.001 &#36; erfaßt (965 Bezirke).</li>
</ul>
</div>
</div>

> **Praxisverbindung zu VL 02:** Ein kurzer EDA-Check vor `.fit(...)` deckt extreme Verhältnis-Ausreißer und Erhebungsgrenzen auf, bevor sie das Modell verzerren.
<!-- notes -->
Schöner Bogen zurück in die allererste Vorlesungsstunde: Damals haben wir an genau dieser Kalifornien-Karte gefragt, wie man tausende Regeln durch Lernen ersetzt. Heute bauen wir das echte Modell darauf und sehen zugleich, warum VL 02 (EDA) kein trockenes Vorgeplänkel war!
:::

### Vier Modellstufen im systematischen Testvergleich

Bauen wir das Bewertungsmodell nun exakt so auf, wie ein professionelles Data-Science-Team vorgeht, nämlich schrittweise vom trivialen Referenzpunkt bis zum regularisierten nichtlinearen Modell, stets gemessen auf denselben **4.128 ungesehenen Testbezirken**:

| Modellstufe | Verwendete Merkmale & Verfahren | Test-RMSE | Test-MAE | Test-$R^2$ | Fachliche Einordnung |
|---|---|---:|---:|---:|---|
| **0. Mittelwert-Baseline** | Keine Merkmale: sagt immer $\bar{y}_{\text{Train}}$ (207.195&nbsp;\$) voraus | 114.486&nbsp;\$ | 90.607&nbsp;\$ | 0,000 | Der Nullpunkt: Wer blind den Durchschnitt rät, liegt im Mittel um fast 91.000&nbsp;\$ (MAE) daneben. |
| **1. Einfache Regression** | Nur 1 Merkmal: mittleres Einkommen `MedInc` | 84.209&nbsp;\$ | 62.991&nbsp;\$ | 0,459 | Ein einziges Merkmal erklärt bereits **46 % der Preisvarianz** (+41.934&nbsp;\$ Hauswert je +10.000&nbsp;\$ Haushaltseinkommen). |
| **2. Multiple Regression (OLS)** | Alle 8 Merkmale linear | 74.558&nbsp;\$ | 53.320&nbsp;\$ | 0,576 | Lage (`Latitude`, `Longitude`), Hausalter und Gebäudestruktur senken den MAE um weitere knapp 10.000&nbsp;\$ auf **58 % erklärte Varianz**. |
| **3. Polynom Grad 2 + Ridge** | Ausreißerfilter im Training (`AveRooms < 25`, `AveOccup < 15`) + StandardScaler + alle Quadrate & Paar-Interaktionen (44 Terme) + Ridge ($\alpha = 50$) + Vorhersage-Clipping (15.000–550.000&nbsp;\$) | **63.076&nbsp;\$** | **44.499&nbsp;\$** | **0,696** | Wechselwirkungen (z. B. `Latitude × Longitude` für Küstennähe und `MedInc × Lage`) steigern das Test-$R^2$ auf **70 %** und halbieren den MAE gegenüber der Baseline! |

Beachten Sie drei lehrreiche Details in Stufe 3: Erstens wurden die extremen Ferienort- und Sammelunterkunfts-Ausreißer (`AveRooms >= 25` oder `AveOccup >= 15`, weniger als 0,5 % der Zeilen) **ausschließlich aus den Trainingsdaten** entfernt, während die 4.128 Testbezirke völlig unangetastet blieben; niemand darf seine Prüfung künstlich leichter machen, indem er unbequeme Testfälle löscht! Zweitens erzeugt `PolynomialFeatures(degree=2)` aus 8 Grundmerkmalen **44 Merkmale** (darunter wertvolle Produktterme wie `Latitude * Longitude`, weil in Kalifornien nicht „Norden allein“ oder „Westen allein“ teuer ist, sondern die diagonale Pazifikküstenlinie von der Bay Area bis San Diego), und `Ridge(alpha=50)` verhindert zuverlässig, daß sich diese 44 eng korrelierten Polynomspalten gegenseitig aufschaukeln. Drittens begrenzen wir die Testvorhersagen per `np.clip(..., 15_000, 550_000)` auf realistische Immobilienpreise, damit einzelne extreme Verhältnis-Ausreißer im unbereinigten Testset (etwa `AveOccup > 500`) quadratische Polynomterme nicht ins Unermeßliche sprengen.

:::slides-only{minutes="3.5" subtitle="Modellvergleich auf 4.128 Testbezirken"}
### Schrittweiser Modellaufbau: von Baseline zu $R^2 = 0{,}7$

| Stufe | Modell (`X_train`, 16.512 Bezirke) | Test-RMSE | Test-MAE | Test-$R^2$ | Einordnung |
|---|---|---:|---:|---:|---|
| **0. Baseline** | Konstanter Mittelwert $\bar{y}_{\text{Train}}$ (207.195&nbsp;\$) | 114.486&nbsp;\$ | 90.607&nbsp;\$ | 0,00 | Referenzpunkt |
| **1. Einfach** | Lineare Regression nur mit `MedInc` | 84.209&nbsp;\$ | 62.991&nbsp;\$ | 0,46 | 1 Spalte erklärt 46 % |
| **2. Multipel** | Lineare Regression mit allen 8 Merkmalen | 74.558&nbsp;\$ | 53.320&nbsp;\$ | 0,58 | + Geographie & Bestand |
| **3. Nichtlinear** | Train-Filter + Polynom Grad 2 (44 Terme) + **Ridge ($\alpha = 50$)** + Clipping | **63.076&nbsp;\$** | **44.499&nbsp;\$** | **0,70** | **MAE halbiert!** |

<div class="ml-card" style="margin-top:0.35rem;padding:0.45rem 0.85rem;">
<ul style="margin:0;">
<li style="font-size:0.84rem;line-height:1.3;margin-bottom:0.2rem;"><strong>Saubere Test-Methodik:</strong> Extreme Verhältnis-Ausreißer (<code>AveRooms &ge; 25</code>, <code>AveOccup &ge; 15</code>) wurden <strong>nur im Training</strong> gefiltert; alle <strong>4.128 Testbezirke</strong> blieben unverändert (Clipping 15k–550k&nbsp;$).</li>
<li style="font-size:0.84rem;line-height:1.3;margin-bottom:0;"><strong>Warum Grad 2?</strong> Kaliforniens Küste verläuft diagonal &rarr; erst die Wechselwirkung <code>Latitude &times; Longitude</code> erfaßt Küstennähe!</li>
</ul>
</div>

> **Praxislektion:** Saubere Datenarbeit an den Trainingsausreißern plus ein regularisiertes lineares Interaktionsmodell schlägt jedes blinde Drauflostrainieren.
<!-- notes -->
Die Tabelle Zeile für Zeile wirken lassen: Von 90.607 $ mittlerem Betragsfehler runter auf 44.499 $ allein mit den Methoden der heutigen Vorlesung! Und gleichzeitig nüchtern bleiben: Warum stehen wir bei R² = 0,70 und noch nicht bei 0,83? Weil scharfe Küsten- und Stadtteilgrenzen nicht glatt polynomial sind; genau dort werden in Vorlesung 05 Baum-Ensembles (Gradient Boosting / Random Forest) noch einmal kräftig zulegen!
:::

### Fehlerdiagnose und Blick in die gelernten Gewichte (OLS vs. Lasso)

Untersuchen wir zum Abschluß in Abbildung 11, **wo** unser Modell gut trifft, **wo** es systematisch irrt und **welche Merkmale** die lineare Vorhersage treiben:
- **Vorhersage gegen Wahrheit (links):** Entlang der grünen Ideallinie ($\hat{y} = y$) ballt sich die große Mehrheit der 4.128 Testbezirke eng im Bereich zwischen 80.000 \$ und 350.000 \$. Rechts bei exakt **500.000 \$** (rote gestrichelte Linie) reihen sich zahlreiche Punkte senkrecht untereinander auf: Im Zensusfragebogen von 1990 lautete das oberste Ankreuzfeld pauschal *„500.000 \$ oder mehr“*, so daß alle teureren Luxusbezirke in der Datenbank bei 500.001 \$ abgeschnitten wurden. Für viele dieser Bezirke sagt unser Modell Werte zwischen 350.000 \$ und 540.000 \$ voraus, während der wahre Marktwert oft deutlich höher lag, im Datensatz aber gekappt wurde. Ein spürbarer Teil des verbleibenden Test-RMSE stammt also nicht aus Schwächen des Algorithmus, sondern aus dieser Erhebungsgrenze der Zielvariable.
- **Standardisierte Gewichte von OLS gegen Lasso (rechts):** Auf standardisierten Merkmalen (Einheit: Preisänderung in Tausend Dollar pro $+1$ Standardabweichung des Merkmals) ist das **Haushaltseinkommen `MedInc` (+85,4 Tsd. \$)** der stärkste positive Treiber. Dahinter stehen zwei stark negative Gewichte für **`Latitude` (−89,7 Tsd. \$)** und **`Longitude` (−87,0 Tsd. \$)**: In Kaliforniens schräger Geographie bedeutet *gleichzeitig kleinerer Breitengrad (weiter südlich) und kleinerer, also stärker negativer Längengrad (weiter westlich zum Pazifik hin)* genau den Schritt aus dem trockenen Landesinneren an die teure Pazifikküste! Beachten Sie außerdem, wie **Lasso ($\alpha = 0{,}03$ auf der 100.000-\$-Originalskala von `MedHouseVal`, entspricht $\alpha = 3.000$ in US-Dollar; grüne Balken)** die kollineare Schaukel zwischen `AveRooms` (−29,4 Tsd. \$ bei OLS) und `AveBedrms` (+33,9 Tsd. \$ bei OLS) auflöst: Lasso setzt `AveRooms` und `Population` **exakt auf 0,0** und behält nur die tragenden Signale!

:::slides-and-book{minutes="3.5" subtitle="Diagnose & Interpretation" title="California Housing: Testvorhersagen & Merkmalsgewichte"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/04-california-housing-case.png" alt="Zweiteilige Grafik zum California-Housing-Testdatensatz: Links Streudiagramm Vorhersage gegen tatsächlichen Hauswert über 4.128 Testbezirke mit enger Punktwolke entlang der grünen Ideallinie und roter Markierung der Zensus-Obergrenze bei 500 Tsd. Dollar; rechts horizontales Balkendiagramm der standardisierten Gewichte für OLS (blau) und Lasso mit alpha=0,03 auf 100k-Skala bzw. 3.000 USD (grün), wobei Einkommen stark positiv, Breiten- und Längengrad stark negativ wirken und Lasso AveRooms sowie Population auf null blendet" />
<span class="ml-caption">Abbildung 11: Links Testvorhersagen (Stufe 3) vs. Wahrheit mit Zensus-Obergrenze; rechts standardisierte Gewichte von OLS vs. Lasso (<em>α</em> = 0,03 auf 100k-Skala = 3.000 USD) [@tibshirani1996lasso; @pace1997california].</span>
</div>

> **Ausblick auf Vorlesung 05:** Glatte Polynome kommen bei Test-$R^2 = 0{,}70$ an ihre natürliche Grenze, weil Immobilienpreise an Küstenlinien und Stadtgrenzen **abrupt springen**; genau dort spielen in VL 05 **Entscheidungsbäume & Ensembles** ihre Stärke aus!
<!-- notes -->
Links die Punktwolke entlang der Ideallinie zeigen (inklusive der am rechten Rand bei 500 Tsd. $ durch das Fragebogen-Limit aufgereihten Luxusbezirke). Rechts zeigen, wie Lasso genau das tut, was wir theoretisch besprochen haben: Die kollineare Schaukel zwischen Zimmerzahl (−29) und Schlafzimmerzahl (+34) wird von Lasso sauber entwirrt, AveRooms und Population verschwinden exakt auf 0!
:::

Den kompletten reproduzierbaren Vier-Stufen-Vergleich setzen Sie in Python in fünfzehn klaren Zeilen um:

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.metrics import root_mean_squared_error, r2_score

X_tr, X_te, y_tr, y_te = train_test_split(X, y * 100_000, test_size=0.20, random_state=42)
clean = (X_tr["AveRooms"] < 25) & (X_tr["AveOccup"] < 15)

ols = LinearRegression().fit(X_tr, y_tr)
poly_ridge = make_pipeline(
    StandardScaler(), PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=50.0)
).fit(X_tr[clean], y_tr[clean])
pred_poly = np.clip(poly_ridge.predict(X_te), 15_000, 550_000)

print("OLS Test-R²:", round(r2_score(y_te, ols.predict(X_te)), 3))
print("Polynom+Ridge Test-RMSE ($):", round(root_mean_squared_error(y_te, pred_poly)))
```

> **Begleitendes `uv`- & Colab-Notebook (Hands-on Regression):** Reproduzieren Sie den gesamten Vier-Stufen-Aufbau, die Residuen-Diagnose sowie den Vergleich OLS vs. Ridge vs. Lasso & `HuberRegressor` selbständig im Übungs-Notebook ([`04_california_housing_regression.ipynb`](/notebooks/exercises/04_california_housing_regression.ipynb) · [In Google Colab öffnen](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/exercises/04_california_housing_regression.ipynb)) und vergleichen Sie Ihre Ergebnisse mit der Musterlösung ([`04_california_housing_regression_loesung.ipynb`](/notebooks/solutions/04_california_housing_regression_loesung.ipynb) · [Lösung in Colab](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/solutions/04_california_housing_regression_loesung.ipynb)). Lokal genügt im Projektverzeichnis `uv sync && uv run jupyter lab`.

---

## Zusammenfassung

*Stufe 2: Synthese & Praxisregeln*

:::slides-only{layout="section" minutes="0.5"}
# Zusammenfassung & Ausblick
## Vom stetigen Zahlenwert zur Klassifikation in Vorlesung 05
:::

### Kritische Bilanz und fünf Regeln für die Praxis

Überblicken wir den Weg dieser vierten Vorlesung, zeigt sich die Kernthese unseres Kurses in kompakter Form: Ein Regressionsmodell lernt, indem es die Abweichung zwischen seiner Vorhersage $\hat{y}$ und den bekannten Zielwerten $y$ über eine **Verlustfunktion** mißt und seine Gewichte (analytisch oder iterativ per **Gradient Descent**) so anpaßt, daß dieser Verlust sinkt. Doch reines Minimieren des Trainingsfehlers genügt niemals: Erst das Zusammenspiel aus **ungesehenen Testdaten**, **passender Fehlerfunktion (MSE vs. MAE)** und **Komplexitätskontrolle (Ridge / Lasso)** trennt tragfähiges Signal von zufälligem Stichprobenrauschen [@domingos2012].

Nehmen Sie für jedes zukünftige Regressionsprojekt diese fünf kompakten Leitplanken mit:

1. **Split & Mittelwert-Baseline vor dem ersten Modell**
   *Problem:* Man feiert scheinbar niedrige Fehlerwerte oder schleust Testwissen in die Skalierung ein. *Praxisregel:* Zuerst `train_test_split`, direkt danach den Fehler des simplen Trainingsmittelwerts $\bar{y}_{\text{Train}}$ notieren und alle `StandardScaler`- bzw. Ausreißerschritte ausschließlich auf `X_train` fitten.
2. **Verlustfunktion nach Ausreißer-Realität wählen (MSE vs. MAE)**
   *Problem:* Einzelne Extremwerte oder Erhebungsfehler verzerren die Kleinste-Quadrate-Gerade für sämtliche Normalfälle. *Praxisregel:* Prüfen Sie per EDA die Ränder von $X$ und $y$ (inklusive künstlicher Deckelungen wie 500.000 \$!). Nutzen Sie MAE oder den kombinierten *Huber-Loss* [@huber1964robust], wenn Ausreißer das Modell nicht dominieren dürfen.
3. **Niemals auf Trainings-$R^2$ hereinfallen**
   *Problem:* Flexible Verfahren wie `k-NN(weights="distance")`, tiefe Bäume oder hochgradige Polynome erzielen mühelos Train-$R^2 \approx 1{,}00$, indem sie Rauschspitzen auswendig lernen. *Praxisregel:* Vergleichen Sie immer Trainings- und Testmetrik nebeneinander; eine große Lücke signalisiert sofort Overfitting.
4. **Vor Gradient Descent, k-NN, Ridge und Lasso zwingend standardisieren**
   *Problem:* Merkmale in großen Einheiten dominieren Distanzen, verformen die Verlustparabel zu engen Zickzack-Schluchten und machen einen gemeinsamen Straffaktor $\alpha$ unbrauchbar. *Praxisregel:* Bauen Sie `StandardScaler()` fest als ersten Schritt in Ihre `scikit-learn`-`Pipeline` ein.
5. **Koeffizienten stets im Verbund (*ceteris paribus*) und nicht kausal lesen**
   *Problem:* Bei korrelierten Spalten kippen OLS-Vorzeichen scheinbar widersprüchlich um, oder Vorhersagegewichte werden als ursächliche Stellhebel mißdeutet. *Praxisregel:* Prüfen Sie Korrelationen vorab, stabilisieren Sie Gewichte mit Ridge oder Lasso und ziehen Sie kausale Schlüsse nur mit Fachexperimenten (A/B-Tests).

:::slides-only{minutes="3"}
### 5 Praxisregeln für jedes Regressionsprojekt
1. **Split & Baseline zuerst:** Vor jedem Training `train_test_split` ziehen und den Testfehler des simplen Mittelwerts $\bar{y}_{\text{Train}}$ als Mindestlatte berechnen.
2. **Loss bewußt wählen:** **MSE/RMSE**, wenn große Einzelfehler stark zählen sollen; **MAE** (oder *Huber* [@huber1964robust]), wenn Ausreißer in den Daten stecken.
3. **Train- vs. Test-Lücke prüfen:** Ein Train-$R^2 = 1{,}00$ ist auf verrauschten Daten kein Triumph, sondern fast sicher **Overfitting** (siehe *k-NN distance*!).
4. **Immer in einer `Pipeline` skalieren:** Vor Gradient Descent, k-NN, Ridge und Lasso gehört `StandardScaler()` zwingend vor das Modell (*nur auf `X_train` gefittet!*).
5. **Gewichte vorsichtig deuten:** $w_j$ gilt nur *ceteris paribus* im Merkmalsverbund und beweist für sich allein **keine Kausalität**.

> **Merksatz:** Ein sauberes lineares oder regularisiertes Modell mit sauberem Test-Split schlägt in der Praxis fast immer ein komplexes Modell ohne systematische Evaluation!
<!-- notes -->
Diese fünf Punkte sind die direkte Checkliste für das eigene Semesterprojekt der Studierenden, sobald eine numerische Zielgröße geschätzt werden soll.
:::

---

## Ausblick

*Über Vorlesungsniveau hinaus & Brücke zu Vorlesung 05*

Über das heutige Fundament hinaus führen drei spannende Linien direkt in Forschung, Unternehmenspraxis und unsere kommenden Kapitel:
- **Von einfachem Gradient Descent zu Adam im Deep Learning ([Vorlesung 07](/07-neuronale-netze/) & [Vorlesung 10](/10-sequenzen-transformer-llm/)):** Eine einzige feste Lernrate $\eta$ für sämtliche Gewichte stößt in tiefen neuronalen Netzen rasch an Grenzen, weil manche Schichten steile und andere extrem flache Gradienten aufweisen. **Diederik P. Kingma und Jimmy Ba** stellten deshalb 2015 auf der International Conference on Learning Representations (ICLR) den Algorithmus **Adam (*Adaptive Moment Estimation*)** vor [@kingma2015adam]. Adam merkt sich für jedes einzelne Gewicht zwei gleitende Durchschnitte: die vergangene Abstiegsrichtung (*Momentum*, wie eine schwere Kugel, die Schwung behält und in engen Schluchten weniger zittert) sowie die typische Größe vergangener Gradienten. Daraus paßt der Algorithmus die effektive Schrittweite **pro Gewicht automatisch** an. Mit weit über hunderttausend Zitationen ist Adam bzw. **AdamW** mit entkoppeltem $L_2$-Weight-Decay (Loshchilov & Hutter [@loshchilov2019adamw]) heute der Standard-Optimierer beim Training fast aller tiefen Netze und großen Sprachmodelle.
- **Intervalle statt Punktzahlen (*Quantilregression*, Koenker & Bassett [@koenker1978quantile]):** In Logistik, Finanzrisiko oder Energiehandel reicht ein einzelner erwarteter Mittelwert $\hat{y}$ oft nicht aus; ein Netzbetreiber muß wissen, welcher Spitzenbedarf mit **95 % Wahrscheinlichkeit nicht überschritten** wird. Durch eine leicht asymmetrische Betrags-Verlustfunktion (*Pinball Loss*) schätzt die **Quantilregression** direkt das 10-%- und 90-%-Quantil und liefert damit belastbare Unsicherheitsbänder statt bloßer Punktschätzungen.
- **Wie geht es nächste Woche in [Vorlesung 05](/05-ueberwachtes-lernen-klassifikation/) weiter?** Heute war die Zielgröße $y$ eine kontinuierliche Zahl. In [Vorlesung 05 (Überwachtes Lernen II: Klassifikation, Entscheidungsbäume & Ensembles)](/05-ueberwachtes-lernen-klassifikation/) wechseln wir zur Vorhersage diskreter Entscheidungen (*Kauf / Kein Kauf*, *Kreditausfall ja / nein*, *Krankheit erkannt / nicht erkannt*). Wir knüpfen dabei nahtlos an Ihre heutige Geradengleichung $w^\top x + b$ an: Über eine S-förmige Sigmoid-Funktion übersetzen wir sie in eine Wahrscheinlichkeit zwischen 0 und 1 und erhalten die **Logistische Regression** als einfachsten linearen Klassifikator. Anschließend lassen wir alle wichtigen **Klassifikationsfamilien** (Logistische Regression, k-NN, Entscheidungsbäume, **Random Forests** und **Gradient Boosting**) anschaulich gegeneinander antreten. Gerade auf tabellarischen Daten übertreffen Baum-Ensembles dabei die glatten Polynome aus unserer heutigen Case Study noch einmal deutlich!

:::slides-only{minutes="3" subtitle="Vertiefende Linien & Vorschau auf Vorlesung 05"}
### Adam, Quantilregression & der Schritt zur Klassifikation
<div class="ml-cols">
<div class="ml-card">
<strong>Über Vorlesungsniveau hinaus</strong>
<ul>
<li><strong>Adaptive Optimierer (Adam [@kingma2015adam] / AdamW [@loshchilov2019adamw], VL 07 &amp; 10):</strong> Automatische Schrittweite pro Gewicht + Momentum &amp; entkoppeltes Weight Decay.</li>
<li><strong>Quantilregression (<em>Pinball Loss</em> [@koenker1978quantile]):</strong> Schätzt statt eines einzelnen Mittelwerts direkt 10-%- und 90-%-Unsicherheitsbänder.</li>
<li><strong>Blick voraus ins Deep Learning:</strong> Dieselbe Schleife aus Loss + Gradient Descent trainiert später Millionen Gewichte.</li>
</ul>
</div>
<div class="ml-card">
<strong>Nächste Woche in Vorlesung 05</strong>
<ul>
<li><strong>Von Zahlen zu Entscheidungen:</strong> Statt y ∈ ℝ sagen wir diskrete Klassen &amp; Wahrscheinlichkeiten voraus (<em>Klassifikation</em>).</li>
<li><strong>Nahtloser Startpunkt:</strong> Wir schicken unsere lineare Summe w · x + b durch eine Sigmoid-Kurve → <strong>Logistische Regression</strong> als einfachster Klassifikator!</li>
<li><strong>Großer Modellvergleich:</strong> Logistische Regression vs. k-NN vs. Entscheidungsbäume vs. <strong>Random Forest &amp; Gradient Boosting</strong>.</li>
</ul>
</div>
</div>

> **Roter Faden:** Behalten Sie die Gleichung $w^\top x + b$ im Kopf: Nächste Woche verwandelt eine einzige S-Kurve dieses Regressionsmodell in unseren ersten Klassifikator!
<!-- notes -->
Den nahtlosen Übergang zu Vorlesung 05 betonen: Nichts von heute war „nur für Regression“. Die Formel w·x + b wird in den ersten zehn Minuten von VL 05 direkt zur Logistischen Regression erweitert, und die Baum-Idee von heute wächst dort zu Random Forests und XGBoost/Gradient Boosting heran!
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Anwendung & Vertiefungs-Challenge*

**Stufe 1: Verständnisfragen (ohne Code beantwortbar)**

1. Ein Kollege trainiert einen `KNeighborsRegressor(n_neighbors=3, weights="distance")` auf 200 historischen Filialumsätzen, berechnet direkt danach `r2_score(y, model.predict(X))` auf denselben 200 Filialen und jubelt über $R^2 = 1{,}00$. Erklären Sie ihm in zwei Sätzen, warum dieses Ergebnis wertlos ist und was er stattdessen messen muß.
2. Sie schätzen Lieferzeiten von Paketen. An 99 % der Tage liegen die Fahrzeiten zwischen 15 und 50 Minuten, doch an drei Wintertagen steckten Lieferwagen wegen Autobahnsperrungen 9 Stunden (540 Minuten) fest. Wie unterscheiden sich eine auf **MSE** und eine auf **MAE** trainierte Regressionsgerade, und welche Kennzahl bildet die typische Alltagslieferzeit besser ab?
3. Beim Training mit Gradient Descent springt Ihr MSE-Verlust nach fünf Epochen von 1.200 über 48.000 und 9.400.000 auf `inf`. Welche beiden Ursachen prüfen Sie als allererstes?

**Stufe 2: Anwendungs- und Interpretationsaufgaben**

4. Im California-Housing-Modell der Stufe 2 (multiple Regression auf standardisierten Merkmalen) hatte `AveBedrms` (Schlafzimmer pro Haushalt) ein Gewicht von +33,9 Tsd. \$, `AveRooms` (Gesamträume pro Haushalt) dagegen −29,4 Tsd. \$. Warum bedeutet das negative Vorzeichen **nicht**, daß größere Häuser in Kalifornien billiger sind, und warum verschwindet `AveRooms` bei Lasso ($\alpha = 0{,}03$ auf 100k-Skala bzw. $\alpha = 3.000$ in USD) auf 0,0?
5. Öffnen Sie das interaktive Sinuskurven-Experiment (oder `notebooks/marimo/04_regression_sinus_gradient.py`), stellen Sie *Polynom-Regression* auf Grad $d = 12$ mit $\alpha = 0{,}00$ und erhöhen Sie anschließend die Ridge-Bremse schrittweise von 0,00 über 0,10 auf 2,00. Notieren Sie, wie sich **Train-$R^2$** und **wahres Test-$R^2$** gegenläufig bewegen!

**Stufe 3: Vertiefungs-Challenge**

6. Öffnen Sie das Begleit-Notebook [`04_california_housing_regression.ipynb`](/notebooks/exercises/04_california_housing_regression.ipynb) und ersetzen Sie in unserem Vier-Stufen-Skript `LinearRegression()` einmal durch `HuberRegressor()` (der kleine Fehler quadratisch wie MSE und große Ausreißer linear wie MAE behandelt) sowie einmal durch `Lasso(alpha=5000)` (entspricht $\alpha = 0{,}05$ auf der 100.000-\$-Skala) auf den 44 standardisierten Polynommerkmalen zweiten Grades. Wie viele der 44 Interaktions- und Quadratterme behält Lasso ungleich null, und welches Test-$R^2$ erreicht dieses ausgedünnte Modell?

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 6 Aufgaben)"}
- **Zu 1:** Bei `weights="distance"` erhält jeder Trainingspunkt bei einer Abfrage an seiner eigenen Position wegen Distanz 0 das volle Gewicht $1/\max(0,\varepsilon)$ und reproduziert exakt seinen eigenen Wert $y_i$, einschließlich jedes Zufallsfehlers (Train-$R^2 = 1{,}00$ per Konstruktion!). Die wahre Prognosegüte zeigt sich erst nach einem vorab gezogenen `train_test_split` auf ungesehenen Testfilialen.
- **Zu 2:** Im MSE wiegt eine Abweichung von 500 Minuten mit $500^2 = 250.000\,\text{Min}^2$ tausendmal schwerer als eine normale Abweichung von 15,8 Minuten ($250\,\text{Min}^2$), zieht die Vorhersage also spürbar nach oben. Eine MAE-Regression orientiert sich am bedingten Median und bildet die reguläre Alltagslieferzeit deutlich robuster ab.
- **Zu 3:** Erstens ist die **Lernrate $\eta$ zu groß** gewählt (Überschießen über das Parabeltal mit Aufschaukeln); zweitens wurde häufig vergessen, die Eingabemerkmale vorab mit `StandardScaler` zu skalieren, so daß Merkmale im Zehnertausender-Bereich riesige Gradienten erzeugen.
- **Zu 4:** Wegen der *ceteris-paribus*-Bedingung mißt das Gewicht von `AveRooms` die Änderung *bei festgehaltener Schlafzimmerzahl und festgehaltenem Einkommen* (und umgekehrt); weil beide Spalten stark miteinander korrelieren (Multikollinearität), teilen sie ihr Signal mit entgegengesetzten Vorzeichen künstlich auf. Lasso streicht die redundante Spalte `AveRooms` exakt auf null und bündelt die Information stabil.
- **Zu 5:** Bei $d = 12, \alpha = 0{,}00$ schmiegt sich das Polynom enger an Rauschpunkte (höheres Train-$R^2$, niedrigeres Test-$R^2$ durch Randschwingungen). Mit Einschalten von $\alpha = 0{,}10$ bis 2,00 sinkt das Train-$R^2$ leicht ab, während das **wahre Test-$R^2$ deutlich ansteigt**, weil die geschrumpften Gewichte das Überschwingen glätten.
- **Zu 6:** Auf den 44 standardisierten Polynomtermen behält `Lasso(alpha=5000)` genau **15 von 44 Termen** ungleich null (unter anderem `MedInc`, `AveOccup`, `Latitude`, `HouseAge`, `Longitude`, `Latitude²`, `AveOccup²` und `MedInc · AveOccup`) und erreicht damit ein **Test-$R^2 = 0{,}593$** (Test-RMSE = 73.020 \$, Test-MAE = 53.947 \$) bei deutlich kompakterer, leichter interpretierbarer Modellstruktur (vollständiger Code in [`04_california_housing_regression_loesung.ipynb`](/notebooks/solutions/04_california_housing_regression_loesung.ipynb)).
:::

---

## Literatur und weitere Links

*Stufe 2/3: Vertiefende Primärquellen, Lehrbücher & interaktive Ressourcen*

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen

- **G. James, D. Witten, T. Hastie, R. Tibshirani & J. Taylor (2023), *An Introduction to Statistical Learning with Applications in Python (ISLP)*, Kapitel 3 (*Linear Regression*) & Kapitel 6 (*Linear Model Selection and Regularization*) [@james2023islp]:** Das weltweit führende, auf [statlearning.com](https://www.statlearning.com/) kostenlos verfügbare Einführungslehrbuch; erklärt einfache und multiple Regression, $R^2$, Interaktionsterme, Multikollinearität sowie die Geometrie von Ridge und Lasso mit klaren Grafiken und direkt ausführbarem Python-Code.
- **P. Domingos (2012), *A Few Useful Things to Know about Machine Learning* [@domingos2012]:** Zwölf zeitlose Seiten über die zentrale Rolle von Generalisierung, Overfitting und das Zusammenspiel aus *Representation + Evaluation (Loss) + Optimization (Gradient Descent)*.
- **A.-M. Legendre (1805) [@legendre1805] & C. F. Gauß (1809, entwickelt 1795) [@gauss1809]:** Die historischen Originalwerke zur Methode der kleinsten Quadrate, beide frei digitalisiert einsehbar (Gallica BnF bzw. Göttinger Digitalisierungszentrum); ein faszinierender Blick darauf, wie die Fehlerrechnung der Astronomie vor über 220 Jahren das Fundament moderner Verlustfunktionen legte.
- **A. E. Hoerl & R. W. Kennard (1970) [@hoerl1970ridge] sowie R. Tibshirani (1996) [@tibshirani1996lasso]:** Die beiden Originalarbeiten hinter Ridge- und Lasso-Regression; Tibshiranis Artikel von 1996 gehört zu den meistzitierten Statistik-Publikationen überhaupt und zeigt bereits das Rauten-Kreis-Diagramm zur automatischen Merkmalsauswahl.
- **D. P. Kingma & J. Ba (2015), *Adam: A Method for Stochastic Optimization* [@kingma2015adam]:** Für alle, die schon jetzt sehen möchten, wie der heutige Gradientenabstieg mit adaptiven Schrittweiten für das Training tiefer Netze (Vorlesung 07) erweitert wird.

### Weitere geprüfte Links

- **Kostenloses Lehrbuch & Python-Labs zu ISLP (Kapitel 3 & 6):** [https://www.statlearning.com/](https://www.statlearning.com/)
- **Offizielle `scikit-learn`-Übersicht zu linearen Modellen, Ridge & Lasso:** [https://scikit-learn.org/stable/modules/linear_model.html](https://scikit-learn.org/stable/modules/linear_model.html)
- **Interaktiver Google ML Crash Course zu Linearer Regression, Loss & Lernrate:** [https://developers.google.com/machine-learning/crash-course/linear-regression](https://developers.google.com/machine-learning/crash-course/linear-regression)
- **Dokumentation zum California-Housing-Datensatz in `scikit-learn`:** [https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
