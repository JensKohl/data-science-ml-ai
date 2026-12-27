---
id: "09"
order: 9
act: 3
title: "Explainable AI (XAI), Bias, Fairness & KI-Regulierung"
subtitle: "Wie wir ML-Entscheidungen nachvollziehen, auf Fairness prüfen und rechtssicher einsetzen"
leitfrage: "Warum trifft ein Modell eine Entscheidung? Sind solche Entscheidungen fair und legal? Was sind Herausforderungen und wie kann man diese lösen?"
duration: "90 Min"
hasSlides: true
status: "ready"
---

## Übersicht und Relevanz

*Stufe 1: Einstieg*

Stellen Sie sich drei konkrete Situationen aus der Praxis vor: Sie beantragen nach dem Studium Ihren ersten Ratenkredit für einen Umzug, und das Online-Portal der Bank lehnt den Antrag innerhalb von zwei Sekunden ohne inhaltliche Begründung ab. Eine Bewerbungsplattform sortiert Ihren Lebenslauf vor dem ersten menschlichen Gespräch automatisch aus. Oder unser feinangepaßtes Bildnetz aus **[Vorlesung 08](/08-computer-vision-cnn/)** meldet auf dem Mikroskopbild einer Blutzelle: *„96,5 % Test-Genauigkeit auf Malaria-Zellen“* [@rajaraman2018malaria]. Würden Sie einem solchen Urteil vertrauen, wenn niemand begründen kann, **warum** das System so entschieden hat?

Am Ende von **[Vorlesung 08](/08-computer-vision-cnn/)** erreichten `MobileNetV2` und `EfficientNet-B0` 96,5 % Patienten-Test-Genauigkeit, unser eigenes `CompactMalariaCNN` 95,3 % und der Vision Transformer `ViT-Tiny` sogar 96,6 % Genauigkeit (97,0 % Recall). In den beiden Röntgenblick-Demos `08_cnn_layer_xray` und `08_vit_layer_xray` konnten wir bereits erste Zwischenaktivierungen und Aufmerksamkeits-Karten betrachten. Doch eine hohe Trefferquote allein verrät im Regelfall noch nicht, *auf welche Merkmale* sich das Modell gestützt hat. Reagiert unser `MobileNetV2` tatsächlich auf den violetten *Plasmodium*-Erreger im Zellinneren, oder nutzt es eine trügerische Abkürzung über den äußeren Zellrand? Und selbst wenn ein Kreditmodell im Durchschnitt 75,2 % richtige Prognosen liefert: Behandelt es junge Berufsanfänger ohne lange Kredithistorie systematisch strenger als etablierte Kunden?

Ebenso zentral ist die zweite Frage unserer Leitfrage: Wann ist eine maschinelle Entscheidung überhaupt **legal, also rechtskonform**? Beim Einsatz von Machine Learning in Europa bedeutet Rechtskonformität konkret die Einhaltung von **vier verbindlichen Rechtsanforderungen**:
1. **Kein verbotener Einsatzzweck (Art. 5 EU AI Act):** Das System darf keine gesetzlich untersagte Praktik ausführen, etwa kein allgemeines *Social Scoring* von Bürgern, keine unterschwellige Manipulation und keine Emotionserkennung am Arbeitsplatz oder an Hochschulen [@eu2024aiact].
2. **Erfüllung der Hochrisiko-Pflichten (Art. 6, Art. 9–15 EU AI Act):** Greift ein Modell in sensible Lebensbereiche wie **Kreditvergabe**, **Bewerberauswahl**, **Hochschulzulassung** oder **medizinische Diagnostik** ein, verlangt das Gesetz nachweisbare Daten- und Bias-Prüfungen, technische Dokumentation, Transparenz über Systemgrenzen und eine wirksame menschliche Aufsicht (*Human-in-the-Loop*) [@eu2024aiact; @eu2026omnibus].
3. **Schutz vor reiner Vollautomatik ohne Einspruchsrecht (Art. 22 DSGVO):** Betroffene dürfen bei Entscheidungen mit erheblicher rechtlicher oder wirtschaftlicher Wirkung (wie einer Kreditablehnung) nicht schutzlos einer rein automatisierten Einzelentscheidung unterworfen werden; sie haben Anspruch auf aussagekräftige Informationen über die Entscheidungslogik, auf Darlegung des eigenen Standpunkts und auf Überprüfung durch einen Menschen [@eu2016gdpr].
4. **Einhaltung des Diskriminierungsschutzes (z. B. AGG):** Weder direkt noch indirekt über Stellvertreter-Merkmale dürfen geschützte Personengruppen unzulässig benachteiligt werden.

Mit diesem neunten Kapitel schließen wir **Teil III (*Deep Learning & Verantwortung*)** ab und verbinden Methodik, Domänenpraxis und Recht entlang dreier Bausteine:
1. **Erklärbare KI (*Explainable AI*, XAI):** Wir machen die Entscheidungsgründe komplexer Modelle nachvollziehbar und untersuchen quantitativ, **welche Eingabemerkmale oder Bildregionen eine Vorhersage wie stark getrieben haben**. Für **tabellarische Daten** nutzen wir **Permutation Feature Importance** [@breiman2001randomforest; @fisher2019mcr], **LIME** [@ribeiro2016lime], **SHAP** und **`TreeSHAP`** [@shapley1953value; @strumbelj2014shapley; @lundberg2017shap; @lundberg2020treeshap] sowie **kontrafaktische Erklärungen** [@wachter2017counterfactual]; für **tiefe Bildnetze** arbeiten wir mit **Feature Maps**, **Grad-CAM** [@selvaraju2017gradcam] und **Multi-Head Self-Attention** [@dosovitskiy2021vit; @oquab2024dinov2].
2. **Algorithmischer Bias & Fairness:** Wir verfolgen Schritt für Schritt, wie Verzerrungen in Daten und Modelle gelangen [@suresh2021harm; @zech2018pneumonia], warum das bloße Löschen sensibler Spalten an korrelierten **Proxy-Variablen** scheitern kann und warum sich drei einleuchtende Fairness-Maße bei unterschiedlichen Basisraten mathematisch widersprechen (**Unmöglichkeitstheorem** [@chouldechova2017fair; @kleinberg2017tradeoffs]).
3. **Rechtsrahmen & zwei vollständige Use Cases (mit je eigenem Live-Labor):** Wir ordnen die vier Risikostufen des **EU AI Act (Verordnung (EU) 2024/1689)** [@eu2024aiact] samt den Anpassungen durch den **Digital Omnibus on AI (Verordnung (EU) 2026/1744)** [@eu2026omnibus] sowie **Artikel 22 DSGVO** [@eu2016gdpr; @eugh2023schufa] ein. Anschließend führen wir zwei Praxis-Audits auf unseren **NIH-Malaria-Zellen** (inklusive interaktivem **Vision-XAI-Explorer** für `MobileNetV2`, `CompactMalariaCNN` und `ViT-Tiny`) sowie auf dem **UCI Statlog German Credit Datensatz** [@hofmann1994germancredit] (inklusive **Fairness-Explorer** und kopierbarer Python-Funktion `run_praxis_audit`) durch.

:::slides-only{minutes="2.5" subtitle="Warum eine hohe Trefferquote allein für den Praxiseinsatz oft nicht ausreicht"}
### Wenn Modelle ohne Begründung entscheiden: Vier Aufgaben für XAI & Fairness
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Typische ML-Entscheidungen in der Praxis</strong>
<ul>
<li><strong>Kredit &amp; Bewerbung:</strong> Ein Portal lehnt einen Kreditantrag oder Lebenslauf in Sekunden ab; ohne Erklärung bleibt unklar, ob ein sachlicher Risikogrund oder ein Datenfehler vorlag.</li>
<li><strong>Medizinische Bilddiagnose (VL 08):</strong> Unser <code>MobileNetV2</code> (96,5 %) und <code>ViT-Tiny</code> (96,6 %) treffen sehr oft richtig, verraten allein durch die Prozentzahl aber noch nicht, <em>welche Bildstelle</em> den Ausschlag gab.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Vier Aufgaben von Erklärbarkeit &amp; Audits</strong>
<ol>
<li><strong>Störsignale entlarven:</strong> Prüfen, ob das Modell echte Fachmerkmale nutzt statt Bildrand oder Gerätelogo [@lapuschkin2019cleverhans; @zech2018pneumonia].</li>
<li><strong>Gezielte Fehlersuche:</strong> Erkennen, bei welchen Fällen oder Gruppen das Modell systematisch irrt.</li>
<li><strong>Fachliches Vertrauen:</strong> Ärztinnen, Prüfern und Kunden nachvollziehbare Gründe liefern [@molnar2025iml].</li>
<li><strong>Fairness &amp; Recht sichern:</strong> Benachteiligung prüfen und DSGVO Art. 22 [@eu2016gdpr] sowie EU AI Act [@eu2024aiact] erfüllen.</li>
</ol>
</div>
</div>
</div>

> Hohe Test-Genauigkeit zeigt, *wie oft* ein Modell im Schnitt richtig liegt; erst **Explainable AI und Fairness-Audits** zeigen, *aus welchen Gründen* es entscheidet und *wen* seine Fehler treffen.
<!-- notes -->
Direkter Brückenschlag zu Vorlesung 08: Letzte Woche erreichten unsere feinangepaßten Bildmodelle (MobileNetV2, EfficientNet-B0 und ViT-Tiny) rund 96,5 % bis 96,6 % Genauigkeit auf den Malaria-Zellen. Heute prüfen wir genau diese Netze mit Grad-CAM, Sanity-Check und Multi-Head-Attention und übertragen dieselbe Sorgfalt auf ein reales Kredit-Scoring.
:::

Nach diesem neunten Kapitel können Sie:
1. Zwischen **intrinsisch interpretierbaren Modellen (*Glass-Box*)** und **nachträglichen Erklärverfahren (*Post-hoc-XAI*)** sowie zwischen **globaler** und **lokaler Erklärbarkeit** unterscheiden und die Prüfregel nach **Cynthia Rudin (2019)** [@rudin2019stop] begründen.
2. Für tabellarische Modelle **Permutation Feature Importance** [@breiman2001randomforest; @fisher2019mcr], **LIME** [@ribeiro2016lime], **SHAP** / **`TreeSHAP`** [@lundberg2017shap; @lundberg2020treeshap] und **kontrafaktische Erklärungen** [@wachter2017counterfactual] anwenden sowie erklären, warum hohe SHAP-Werte **keine Kausalität** beweisen.
3. Für tiefe Bildmodelle **Feature Maps**, **Pixel-Saliency** [@simonyan2014saliency] (samt **Sanity-Check** nach **Adebayo et al., 2018** [@adebayo2018sanity]), **Grad-CAM** [@selvaraju2017gradcam] in PyTorch und **Multi-Head Self-Attention** [@schmidhuber1992fastweights; @dosovitskiy2021vit; @oquab2024dinov2] interpretieren.
4. Erklären, wie **Geräte-, Auswahl-, Zielvariablen- und Proxy-Bias** entstehen, warum das Löschen einer Spalte (*Fairness through Unawareness*) an Stellvertreter-Merkmalen scheitern kann und was das **Unmöglichkeitstheorem der Gruppen-Fairness** [@chouldechova2017fair; @kleinberg2017tradeoffs] für die Praxis bedeutet.
5. KI-Anwendungen rechtskonform in die **vier Risikoklassen des EU AI Act** [@eu2024aiact; @eu2026omnibus] einordnen (einschließlich Bias-Prüfdaten nach Art. 4a, Verboten nach Art. 5 und Betroffenenrechten nach Art. 22 DSGVO) und die wiederverwendbare Audit-Vorlage `run_praxis_audit` auf eigene Datensätze übertragen.

---

## Kurze Einführung: Grundproblem und Modellwahl

*Stufe 1: Einstieg*

:::slides-only{layout="section" minutes="0.5"}
# 1. Grundproblem & Modellwahl
## Glass-Box vs. Black-Box, Clever-Hans-Shortcuts & die XAI-Landkarte
:::

### Glass-Box vs. Black-Box und die Prüfregel nach Cynthia Rudin

In den bisherigen Kapiteln haben wir zwei grundlegend verschiedene Modellklassen kennengelernt:
- **Intrinsisch interpretierbare Modelle (*Glass-Box-Modelle*):** Bei einer **Linearen oder Logistischen Regression** (**Vorlesung 04 & 05**) mit zehn standardisierten Merkmalen oder einem flachen **Entscheidungsbaum** der Tiefe 3 liegt die gesamte Entscheidungslogik offen in der Modellstruktur. Sie können jedes einzelne Gewicht $w_j$ samt Vorzeichen direkt ablesen oder die drei Ja/Nein-Fragen von der Wurzel bis zum Blatt Schritt für Schritt mitverfolgen [@molnar2025iml].
- **Komplexe *Black-Box*-Modelle:** Ein **Gradient-Boosting-Ensemble** aus 150 Bäumen (**Vorlesung 05**), ein tiefes **MLP** mit 328.000 Gewichten (**Vorlesung 07**) oder ein `MobileNetV2` mit 3,5 Millionen Parametern (**Vorlesung 08**) verrechnet tausende nichtlineare Zwischenschritte. Zwar liegen sämtliche Gewichte als Zahlen im Arbeitsspeicher vor, doch kein Mensch kann aus Millionen Einzelparametern unmittelbar ablesen, warum ein konkreter Kreditantrag abgelehnt wurde. **Ein solches Modell erklärbar zu machen bedeutet daher:** Mit mathematischen Prüfwerkzeugen sichtbar zu machen, *welche Eingabemerkmale oder Bildregionen die Vorhersage um wieviel nach oben oder unten verschoben haben*.

In älteren Lehrbüchern liest man häufig die pauschale Behauptung, genauere Modelle seien *zwangsläufig* weniger interpretierbar. Die Informatikerin und Statistikerin **Cynthia Rudin** widersprach dieser Pauschalannahme **2019** in einer grundlegenden Arbeit in *Nature Machine Intelligence* [@rudin2019stop]: Ob eine Black-Box überhaupt genauer ist als eine Glass-Box, hängt entscheidend vom **Datentyp** ab (Abbildung 1):
- **Auf strukturierten Tabellen (z. B. Kredit-, Klinik- oder Verwaltungsdaten)** tragen die einzelnen Spalten bereits klare fachliche Bedeutung (Girokonto-Saldo, Kreditlaufzeit, Alter). Hier erreichen sorgfältig aufbereitete transparente Modelle oft fast dieselbe Vorhersagegüte wie komplexe Baum-Ensembles oder tiefe Netze. Auf unserem heutigen **UCI German Credit Datensatz** (1.000 reale Kreditanträge [@hofmann1994germancredit]) erreicht die transparente **Logistische Regression** einen Test-ROC-AUC von **77,0 %**, während **Gradient Boosting** bei **79,3 %** und der **Random Forest** bei **80,4 %** liegen (Abbildung 1, linkes Panel). Ob 2,3 bis 3,4 Prozentpunkte Unterschied den Verzicht auf direkte Einsehbarkeit rechtfertigen, muß in Hochrisiko-Anwendungen sorgfältig abgewogen und begründet werden [@rudin2019stop]!
- **Auf unstrukturierten Rohsignalen (Bildern, Audio, Freitext)** trägt ein einzelnes Pixel dagegen keinerlei eigenständige Fachbedeutung. Auf unseren NIH-Malaria-Zellen (**Vorlesung 08**, strenger Patienten-Split mit 3.585 Testzellen) kommen flache Glass-Box-Modelle auf Rohpixeln nur auf **64,2 %** (Logistische Regression) bis **64,4 %** (Entscheidungsbaum Tiefe 3), und selbst ein vollvernetztes **Pixel-MLP** (3,18 Mio. Parameter) bleibt bei **67,9 %** stecken. Tiefe Bildarchitekturen springen dagegen auf **95,3 %** (`CompactMalariaCNN`), **96,5 %** (`MobileNetV2` / `EfficientNet-B0`) und **96,6 %** (`ViT-Tiny`, Abbildung 1, rechtes Panel). Erst tiefe Schichten formen aus rohen Pixeln sinnvolle Konzepte (**Repräsentationslernen, Vorlesung 07 & 08**). Genau dort sind komplexe Netze alternativlos und **nachträgliche Erklärverfahren (*Post-hoc-XAI*)** unverzichtbar.

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/09-rudin-check-spektrum.png" alt="Zweiteiliger Balkenvergleich zum empirischen Rudin-Check: Links strukturierte Kredit-Tabelle UCI German Credit (Test-ROC-AUC: Baum Tiefe 3 73,6 %, Logistische Regression 77,0 %, Gradient Boosting 79,3 %, Random Forest 80,4 %); Rechts unstrukturierte Rohbilder NIH Malaria aus Vorlesung 08 auf 3.585 Patiententestzellen (Test-Accuracy: Baum Tiefe 3 64,4 %, Logistische Regression 64,2 %, Pixel-MLP 67,9 % gegenüber CompactCNN 95,3 %, MobileNetV2 Phase 2 96,5 % und ViT-Tiny 96,6 %)" />
<span class="ml-caption"><strong>Abbildung 1:</strong> Empirischer <strong>Rudin-Check</strong> [@rudin2019stop] auf unseren Kurs-Datensätzen: Links auf strukturierten Kredit-Tabellen [@hofmann1994germancredit] liegt die direkt einsehbare Logistische Regression (77,0 % AUC) dicht hinter den Baum-Ensembles (79,3 % bis 80,4 %); rechts auf Mikroskop-Rohbildern [@rajaraman2018malaria] schlagen tiefe Bildnetze (95,3 % bis 96,6 %) flache Modelle auf Rohpixeln (64,2 % bis 67,9 %) um über 30 Prozentpunkte.</span>
</div>

:::slides-only{minutes="2.5" subtitle="Wann brauchen wir überhaupt eine Black-Box?"}
### Glass-Box vs. Black-Box und die Prüfregel nach Rudin (2019)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Intrinsisch interpretierbar („Glass-Box“) [@molnar2025iml]</strong>
<ul>
<li><strong>Beispiele:</strong> Lineare / Logistische Regression, flacher Entscheidungsbaum (Tiefe ≤ 3), kurze Regellisten.</li>
<li><strong>Stärke:</strong> Entscheidungsweg ist zu <strong>100 % direkt ablesbar</strong>; kein zweites Näherungsverfahren nötig.</li>
<li><strong>Kredit-Tabellen (UCI German Credit [@hofmann1994germancredit]):</strong> Logistische Regression (77,0 % AUC) ist <strong>fast genauso treffsicher</strong> wie Gradient Boosting (79,3 % AUC, nur 2,3 %-Punkte Abstand).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Komplexe Black-Box + Post-hoc-XAI [@rudin2019stop]</strong>
<ul>
<li><strong>Beispiele:</strong> Random Forest, Gradient Boosting (150+ Bäume), tiefe MLPs, CNNs &amp; Vision Transformer.</li>
<li><strong>Unverzichtbar bei Rohsignalen (VL 08):</strong> Auf Malaria-Zellen schlagen <code>MobileNetV2</code> (<strong>96,5 %</strong>) und <code>ViT-Tiny</code> (<strong>96,6 %</strong>) flache Rohpixel-Modelle (64,2 % bis 67,9 %) um über 30 %-Punkte.</li>
<li><strong>Folge:</strong> Hier müssen Werkzeuge die Gründe <strong>nachträglich (post-hoc)</strong> sichtbar machen.</li>
</ul>
</div>
</div>
</div>

> **Prüfregel nach Rudin [@rudin2019stop]:** Trainieren Sie auf tabellarischen Hochrisiko-Daten immer zuerst ein transparentes Glass-Box-Modell als Referenz; setzen Sie Black-Box plus Post-hoc-XAI erst ein, wenn der Genauigkeitsgewinn auf Testdaten nachweislich relevant ist.
<!-- notes -->
Diese Differenzierung bewahrt Studierende vor zwei entgegengesetzten Fehlern: Weder sollte man bei einem 18-Spalten-Kreditformular blind ein tiefes Netz ohne transparente Referenz bauen, noch kann man Mikroskopbilder mit einer linearen Gleichung auf Einzelpixeln diagnostizieren.
:::

### Der Clever-Hans-Effekt: Wenn Modelle für hohe Testwerte das Falsche lernen

Warum genügt selbst ein sauber abgetrennter Testdatensatz mit 95 % Trefferquote nicht, um einem komplexen Modell blind zu vertrauen? Der Name des Phänomens stammt aus der Psychologiegeschichte des frühen 20. Jahrhunderts: Das Berliner Pferd **„der Kluge Hans“** konnte scheinbar addieren, subtrahieren und Brüche berechnen, indem es das Ergebnis mit dem Huf klopfte. Erst eine systematische Versuchsreihe des Psychologen **Oskar Pfungst (1907)** [@pfungst1907klugehans] deckte auf, daß das Pferd überhaupt nicht rechnete: Es beobachtete winzige, unbewußte Kopf- und Augenbrauenbewegungen seines Fragestellers, sobald die richtige Klopfzahl erreicht war, und versagte sofort, wenn der Fragesteller die Lösung selbst nicht kannte [@lapuschkin2019cleverhans].

Exakt solche **Clever-Hans-Prädiktoren (*Shortcut Learning*)** entstehen im Machine Learning immer dann, wenn Trainings- und Testdaten unter denselben äußeren Bedingungen erhoben wurden (etwa im selben Krankenhaus, mit demselben Gerätetyp oder aus demselben Fotoportal) und deshalb **beide** dasselbe zufällige Begleitmerkmal enthalten. Weil dieses Störsignal sowohl im Training als auch im Test zuverlässig mit dem Zielwert zusammenfällt, belohnt sogar die ungesehene Testmenge die falsche Abkürzung:
1. **Das Fotografen-Wasserzeichen auf Pferdefotos (*Lapuschkin et al., Nature Communications 2019* [@lapuschkin2019cleverhans]):** Ein etabliertes Bilderkennungsmodell für den Pascal-VOC-Benchmark erkannte die Klasse *„Pferd“* mit hoher Test-Genauigkeit. Eine Heatmap-Analyse zeigte jedoch, daß rund ein Fünftel der Pferdebilder unten links denselben Copyright-Schriftzug eines Fotoportals trug. Kopierte man dieses kleine Wasserzeichen auf das Foto eines roten Sportwagens, stufte das Modell das Auto sofort mit hoher Konfidenz als *„Pferd“* ein!
2. **Wolf oder Husky über den Schneehintergrund (*Ribeiro, Singh & Guestrin, KDD 2016* [@ribeiro2016lime]):** Ein Bildklassifikator sollte Wölfe von Huskys unterscheiden und erreichte scheinbar gute Testwerte, weil fast alle Wolfsfotos auf verschneitem Boden und fast alle Huskyfotos auf Gras aufgenommen worden waren. Erst als ein Erklärverfahren die genutzten Bildbereiche einblendete, sahen die Testpersonen sofort, daß das Netz den Hundekopf völlig ignorierte und nur nach **Schnee im Hintergrund** suchte.
3. **Das eingebrannte `PORTABLE`-Gerätekürzel auf Röntgenbildern (*Zech et al., PLOS Medicine 2018* [@zech2018pneumonia]):** Ein tiefes CNN zur Erkennung von Lungenentzündungen erzielte im Trainingskrankenhaus hervorragende Test-AUC-Werte, brach beim Einsatz in externen Kliniken jedoch spürbar ein. Die Ursache: Auf der Intensivstation mit besonders vielen Schwerkranken wurden mobile Röntgenscanner genutzt, die in der Bildecke das Metallkürzel `PORTABLE` einblendeten. Das Netz hatte gelernt, das Gerätelogo als bequeme Risiko-Abkürzung zu lesen, statt ausschließlich das Lungengewebe zu beurteilen!

Beachten Sie die methodische Pointe hinter dem Klinik-Beispiel: Dort lag **kein Datenleck** im üblichen Sinne vor; Trainings- und Testpatienten waren strikt getrennt (**Vorlesung 06**). Weil aber beide Teildatensätze aus demselben Krankenhaus mit demselben Gerätepark stammten, steckte das `PORTABLE`-Logo in Training **und** Test, und der interne Testfehler blieb täuschend niedrig!

:::slides-only{minutes="2.5" subtitle="Warum selbst ein sauber abgetrennter Testdatensatz Störsignale oft übersieht"}
### Der Clever-Hans-Effekt: Richtige Vorhersage aus falschen Gründen
- **Ursprung („Kluger Hans“, 1904/1907):** Das Pferd löste scheinbar Rechenaufgaben, las in Wahrheit aber unbewußte Körperzeichen des Fragestellers [@pfungst1907klugehans; @lapuschkin2019cleverhans].
- **Pferde-Wasserzeichen [@lapuschkin2019cleverhans]:** Bildmodell erkannte „Pferd“ am Fotografen-Schriftzug unten links; dasselbe Wasserzeichen auf einem Auto machte das Auto zum „Pferd“.
- **Wolf vs. Husky [@ribeiro2016lime]:** Klassifikator entschied anhand von **Schnee im Hintergrund** statt anhand des Tieres.
- **Klinik-Röntgenscanner [@zech2018pneumonia]:** Pneumonie-CNN las das eingebrannte Gerätelogo `PORTABLE` mobiler Intensivstations-Scanner statt die Lunge und verlor in anderen Kliniken deutlich an Güte.

> **Merksatz:** Stammen Trainings- und Testdaten aus derselben Umgebung (etwa derselben Klinik), enthalten **beide** dieselben zufälligen Begleitsignale (z. B. Gerätelogos); der interne Testfehler bleibt niedrig, und erst **XAI** oder ein **externer Standort-Test** deckt die Abkürzung auf!
<!-- notes -->
Das Röntgenbeispiel von Zech et al. (2018) zeigt eindrucksvoll, warum Evaluation (Vorlesung 06) und XAI (Vorlesung 09) zusammengehören: Trotz sauber getrenntem Patienten-Testsplit blieb der Shortcut im internen Test unsichtbar, weil Train und Test denselben Scannerpark teilten.
:::

### Die XAI-Landkarte: Drei Grundfragen zur Einordnung jedes Verfahrens

Damit Sie in der Vielzahl veröffentlichter XAI-Methoden sofort das passende Werkzeug auswählen, ordnen wir jedes Verfahren anhand von **drei einfachen Fragen** ein (Abbildung 2 [@molnar2025iml]):
1. **Wann entsteht die Erklärbarkeit? Intrinsisch (*vorab durch ein einfaches Glass-Box-Modell*) vs. Post-hoc (*nachträglich auf einem bereits trainierten komplexen Modell*).**
2. **Was soll erklärt werden? Global (*Welche Merkmale treiben das Gesamtmodell im Durchschnitt über alle Datenpunkte?*) vs. Lokal (*Warum hat das Modell für genau diese eine Person $x_i$ oder dieses eine Mikroskopbild so entschieden?*).** Zum Aufspüren systematischer Fehler brauchen Entwickler meist globale Übersichten; für eine abgelehnte Kreditkundin oder eine ärztliche Einzeldiagnose zählt dagegen eine präzise lokale Erklärung.
3. **Greift das Verfahren in die Modellstruktur ein? Modellagnostisch (*behandelt das Modell von außen als Black-Box, funktioniert also identisch auf SVM, Random Forest und neuronalem Netz*) vs. Modellspezifisch (*nutzt innere Bausteine wie Baumverzweigungen bei `TreeSHAP` oder Faltungsschichten und Ableitungen bei `Grad-CAM` und ist dadurch oft wesentlich schneller und exakter*).**

**Zentrale Abgrenzung vorweg:** Kein XAI-Verfahren beweist von sich aus eine reale **Ursache-Wirkungs-Beziehung (Rückblick Vorlesung 02: Korrelation $\neq$ Kausalität)**! XAI beantwortet präzise die Frage *„Auf welche Merkmale stützt sich die Rechenformel unseres Modells?“*, nicht automatisch *„Was verursacht das Phänomen in der Außenwelt?“*.

:::slides-and-book{minutes="3.0" subtitle="Systematische Einordnung aller Erklärverfahren" title="Die XAI-Landkarte: Intrinsisch vs. Post-hoc und Global vs. Lokal"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/09-xai-taxonomie.drawio.svg" alt="Zweidimensionale Übersichtstabelle der Erklärbaren KI (XAI) mit zwei Spalten (Links: Intrinsisch interpretierbar / Glass-Box ab Werk; Rechts: Post-hoc-Erklärung nachträglich auf Black-Box) und zwei Zeilen (Oben GLOBAL: Welche Regeln nutzt das Gesamtmodell im Durchschnitt? Unten LOKAL: Warum wurde genau dieser Einzelfall so entschieden?), ergänzt um die Prüfregel für Hochrisiko-Tabellen in der Fußleiste" />
<span class="ml-caption"><strong>Abbildung 2:</strong> Einordnung der wichtigsten Verfahren der <strong>Erklärbaren KI (XAI)</strong> nach <strong>Molnar</strong> [@molnar2025iml] und <strong>Rudin</strong> [@rudin2019stop] entlang der Achsen <strong>Intrinsisch vs. Post-hoc</strong> sowie <strong>Global vs. Lokal</strong>.</span>
</div>

> **Fahrplan für Abschnitt 2:** Wir starten rechts oben mit **globaler Wichtigkeit (Permutation Importance)**, gehen rechts unten zu **lokalen Einzelfall-Erklärungen für Tabellen (`LIME`, `TreeSHAP`, Kontrafakten)** und untersuchen anschließend **tiefe Bildnetze (Feature Maps, `Grad-CAM`, Self-Attention)**.
<!-- notes -->
Diese 2x2-Matrix gibt den Studierenden ein klares Ordnungsraster für den gesamten Methodenteil: Jedes Verfahren hat in genau einem dieser vier Felder seinen festen Platz.
:::

---

## Detaillierung: Methoden der Erklärbaren KI im Detail

*Stufe 2: Funktionsweise Schritt für Schritt, Zahlenbeispiele, Stärken & Grenzen*

:::slides-only{layout="section" minutes="0.5"}
# 2. Methoden der Erklärbaren KI
## Tabellarisches XAI (Permutation, LIME, SHAP) & Visuelles XAI (Grad-CAM, Attention)
:::

### Tabellarisches XAI I: Warum Baum-Gini täuscht und Permutation Feature Importance unverzerrt mißt

Starten wir rechts oben in unserer XAI-Landkarte bei der **globalen Merkmalswichtigkeit**: *Welche Spalten tragen das Modell auf neuen, ungesehenen Fällen tatsächlich?*

Aus **Vorlesung 05** kennen Sie bereits die voreingestellte Eigenschaft `.feature_importances_` von Entscheidungsbäumen und Random Forests in `scikit-learn` (**Gini- bzw. Impurity-Importance**). Sie addiert über alle Knoten aller Bäume auf, um wieviel die Gini-Unreinheit bei Schnitten über ein bestimmtes Merkmal gesunken ist. Diese bequeme Standardkennzahl hat jedoch **zwei gravierende Konstruktionsfehler** [@breiman2001randomforest; @molnar2025iml]:
1. **Sie mißt ausschließlich auf den Trainingsdaten:** Wenn ein tiefer Baum bloßes Zufallsrauschen auswendig lernt (**Overfitting**), sinkt die Trainings-Unreinheit bei jedem dieser Zufallsschnitte, und das verrauschte Merkmal wird fälschlich für wichtig erklärt!
2. **Sie bevorzugt Spalten mit vielen verschiedenen Einzelwerten (*High-Cardinality Bias*):** Um diesen Effekt auf unserem Kreditdatensatz sichtbar zu machen, haben wir den 18 echten Kreditmerkmalen eine 19. komplett sinnlose Spalte `zufalls_antrags_nr` (**Zufällige Antrags-ID**) hinzugefügt (eine gewürfelte sechsstellige Zahl zwischen 100.000 und 999.999 ohne jeden Zusammenhang zur Rückzahlung). Weil eine sechsstellige Zahl fast an jedem Knoten passende Trennschwellen zum Auswendiglernen bietet, weist die Gini-Importance eines ungebremsten Random Forests dieser völlig wertlosen Zufallsnummer **8,0 % Wichtigkeit** zu, fast genauso viel wie der echten Kreditlaufzeit (8,4 %, Abbildung 3, roter Balken oben)!

Wie mißt man globale Wichtigkeit statt dessen unverzerrt und für beliebige Modelltypen? Die Lösung führte **Leo Breiman** **2001** ein [@breiman2001randomforest] und wurde von **Aaron Fisher, Cynthia Rudin und Francesca Dominici (2019)** für beliebige Modellklassen verallgemeinert [@fisher2019mcr]: **Permutation Feature Importance** auf den zurückgehaltenen **Testdaten**.

Verfolgen wir das Prinzip Schritt für Schritt an einem konkreten **Mini-Ausschnitt von vier Testpersonen** für die Spalte `checking_status` (**Girokonto-Saldo**):

| Testperson | Laufzeit | Kredithöhe | Girokonto-Saldo (**Original**) | Girokonto-Saldo (**zufällig gemischt**) | Wahrer Ausgang $y$ |
|---|---|---|---|---|---|
| **Person 1** | 18&nbsp;Mon. | 1.049&nbsp;DM | **< 0&nbsp;DM** *(überzogen)* | ≥ 200&nbsp;DM *(stammte von Person 2)* | Ausfall (1) |
| **Person 2** | 12&nbsp;Mon. | 2.100&nbsp;DM | **≥ 200&nbsp;DM** *(Guthaben)* | < 0&nbsp;DM *(stammte von Person 1)* | Rückzahlung (0) |
| **Person 3** | 24&nbsp;Mon. | 3.500&nbsp;DM | **kein Girokonto** | 0 bis 200&nbsp;DM *(stammte von Person 4)* | Rückzahlung (0) |
| **Person 4** | 36&nbsp;Mon. | 6.200&nbsp;DM | **0 bis 200&nbsp;DM** | kein Girokonto *(stammte von Person 3)* | Ausfall (1) |

Was passiert bei diesem gezielten Mischen einer einzigen Spalte im Detail?
1. **Schritt 1 (Referenzgüte des fertigen Modells messen):** Wir nehmen das bereits fertig trainierte Modell unverändert und messen seine Vorhersagegüte auf dem unberührten Testset (beim ungebremsten Random Forest mit Zufalls-ID liegt der Test-ROC-AUC bei 0,814).
2. **Schritt 2 (Genau eine Spalte unter den Testpersonen vertauschen):** Wir lassen alle 18 anderen Spalten jeder Testperson unangetastet und würfeln **nur die Einträge der Spalte `checking_status` (Girokonto-Saldo)** zufällig unter den Testzeilen durcheinander (Spalte 5 der Tabelle). Beachten Sie **drei entscheidende Eigenschaften** dieses Tricks:
   - **Die realistische Wertverteilung der Spalte bleibt zu 100 % erhalten:** Dieselben Kontostände kommen nach dem Mischen exakt genauso oft vor wie vorher (identischer Mittelwert, identische Streuung, identische Kategorienanteile; es entstehen keine künstlichen Fantasiezahlen).
   - **Jede echte inhaltliche Verbindung zur jeweiligen Person wird gekappt:** Person 1 bekommt zufällig das Guthaben von Person 2 zugelost, Person 2 den Dispo von Person 1. Die Spalte trägt für diese Person also nur noch informationsloses Rauschen!
   - **Das Modell wird dabei bewußt NICHT neu trainiert:** Wir fragen das *bestehende, eingefrorene* Modell auf der Tabelle mit der gemischten Spalte ab. Warum? Weil wir wissen wollen, wie stark **dieses konkrete Modell** im Einsatz auf den Girokonto-Saldo angewiesen ist! Würden wir nach dem Mischen ein neues Modell trainieren, würde das neue Modell auf korrelierte Nachbarspalten (z. B. Sparguthaben) ausweichen, der Fehler bliebe klein, und wir würden fälschlich glauben, das ursprüngliche Modell habe den Girokonto-Saldo gar nicht genutzt.
3. **Schritt 3 (Qualitätsverlust = wahre Wichtigkeit):** Jetzt messen wir den Test-ROC-AUC erneut (und wiederholen das Mischen 80-mal für einen stabilen Mittelwert):
   - Beim Mischen von **Girokonto-Saldo (`checking_status`)** stürzt der Test-ROC-AUC massiv um **0,152 Punkte** ab (56,9 % der gesamten Modellwichtigkeit, Abbildung 3, türkiser Balken): Ohne den wahren Kontostand verliert das Modell seinen wichtigsten Kompaß!
   - Mischen wir dagegen die **Zufällige Antrags-ID (`zufalls_antrags_nr`)**, schwankt die Testgüte nur um rund 0,011 AUC-Punkte (**3,9 % geringfügiges Stichprobenrauschen** auf 250 Testfällen statt 8,0 % Gini-Scheinwichtigkeit, während Girokonto-Saldo von 10,4 % Gini auf **56,9 %** springt, Abbildung 3 oben)!

<div class="ml-diagram-lg ml-diagram-with-caption">
<img src="/figures/09-permutation-vs-gini.png" alt="Balkenvergleich zwischen Baum-Gini-Importance (auf Trainings-Splits) und Permutation Feature Importance (auf ungesehenen Testdaten) auf dem UCI German Credit Datensatz inklusive einer künstlichen sechsstelligen Zufalls-Antrags-ID: Während Baum-Gini die komplett wertlose Zufalls-ID mit 8,0 % fast genauso hoch bewertet wie die echte Kreditlaufzeit (8,4 %, rot hervorgehoben), drückt Permutation Importance sie auf 3,9 % Restrauschen und hebt Girokonto-Saldo (56,9 %), Kreditlaufzeit (10,0 %), Kredithöhe (6,3 %), Kredithistorie (5,8 %) und Verwendungszweck (5,7 %) als die wahren Generalisierungs-Treiber hervor" />
<span class="ml-caption"><strong>Abbildung 3:</strong> Auflösung der <strong>Gini-Falle</strong> aus Vorlesung 05 auf dem <strong>UCI German Credit Datensatz</strong> [@hofmann1994germancredit]: Die auf Trainings-Splits berechnete Gini-Importance fällt auf die künstliche <code>zufalls_antrags_nr</code> herein (8,0 %, fast gleichauf mit der Kreditlaufzeit bei 8,4 %), während <strong>Permutation Feature Importance</strong> [@breiman2001randomforest; @fisher2019mcr] auf den Testdaten den Girokonto-Saldo (56,9 %) klar als Haupttreiber identifiziert.</span>
</div>

*(Methodische Grenze bei stark korrelierten Zwillingsmerkmalen: Enthält ein Datensatz z. B. sowohl Wohnfläche in m² als auch Zimmerzahl und Sie mischen nur die Wohnfläche, entstehen unplausible Testzeilen wie „22 m² mit 6 Zimmern“, und die Wichtigkeit teilt sich auf beide Spalten auf. Bei eng gekoppelten Merkmalen empfiehlt sich deshalb ergänzend das gemeinsame Mischen zusammengehöriger Merkmalsgruppen [@molnar2025iml].)*

:::slides-only{minutes="2.5" subtitle="Lösung des Gini-Problems aus Vorlesung 05"}
### Globale Wichtigkeit: Gini-Falle vs. Permutation Feature Importance
<div class="ml-cols-wide">
<div class="ml-stack">
<div class="ml-card ml-img-card">
<img src="/figures/09-permutation-vs-gini.png" alt="Vergleich Baum-Gini-Importance auf Trainingsdaten (überschätzt Zufalls-Antrags-ID mit 8,0 %) gegen Permutation Feature Importance auf Testdaten (senkt Zufalls-ID auf 3,9 % Restrauschen und hebt Girokonto-Saldo mit 56,9 % hervor)" />
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Ablauf &amp; Befund auf UCI German Credit [@breiman2001randomforest; @fisher2019mcr]</strong>
<ol>
<li><strong>Modell einfrieren:</strong> Fertig trainiertes Modell unverändert lassen (kein Neutraining!).</li>
<li><strong>Eine Spalte mischen:</strong> Einträge genau einer Spalte unter den Testpersonen zufällig vertauschen.</li>
<li><strong>Test-AUC-Verlust messen:</strong> Starker Einbruch = echter Treiber (Girokonto-Saldo: 56,9 %); die wertlose Zufalls-ID fällt von <strong>8,0 % Gini</strong> auf bloßes Rauschen (3,9 %)!</li>
</ol>
</div>
</div>
</div>

> **Praxis-Regel:** Verlassen Sie sich bei Baum-Modellen niemals blind auf `.feature_importances_` (Trainings-Gini), sondern prüfen Sie die **Permutation Importance auf ungesehenen Validierungs- oder Testdaten**!
<!-- notes -->
Links im großen Diagramm steckt der entscheidende Aha-Moment: Die sechsstellige Zufalls-Antragsnummer hat null Bezug zur Kreditrückzahlung, bekommt per Gini-Importance im ungebremsten Random Forest aber 8,0 % Wichtigkeit! Erst das zufällige Vertauschen der Spalte auf dem Testset zeigt sofort, daß die Test-Güte ohne diese Zufallszahl kaum leidet.
:::

---

### Tabellarisches XAI II: Lokale Einzelfall-Erklärungen mit LIME, SHAP und Kontrafakten

Eine globale Rangliste hilft einer abgelehnten Kundin wenig: Selbst wenn der Girokonto-Saldo im Durchschnitt über 1.000 Personen das wichtigste Merkmal ist, könnte **ihr konkreter Antrag** an der Kreditlaufzeit oder am Alter gescheitert sein. Für die untere rechte Ecke unserer XAI-Landkarte (**lokale Post-hoc-Erklärungen**) betrachten wir daher denselben realen Einzelfall aus unserem Testset durch alle drei modernen Werkzeuge hindurch:

> **Unser durchgehender Prüffall: Kreditantrag 21jähriger Berufsanfänger (`X_test[4]` aus `UCI German Credit`):** Ein 21jähriger Berufsanfänger beantragt 1.049 DM für 18 Monate Laufzeit (Möbel/Ausstattung), wohnt zur **Miete**, hat aktuell ein überzogenes **Girokonto < 0 DM** und < 100 DM Sparguthaben, hat frühere Kreditverpflichtungen außerhalb der Hausbank jedoch stets pünktlich bedient (und zahlte auch diesen Kredit in der Realität ordnungsgemäß zurück, `y_true = 0`!). Unser Gradient-Boosting-Modell sagt für ihn **56,8 % Ausfallrisiko** voraus und **lehnt den Antrag ab** (Entscheidungsschwelle $\tau = 0{,}50$, griechisch *Tau* zur klaren Abgrenzung vom Zeitindex $t$ ab Vorlesung 10). *Warum?*

#### 1. LIME (*Local Interpretable Model-agnostic Explanations*, Ribeiro, Singh & Guestrin 2016 [@ribeiro2016lime])

Die Grundidee von **LIME** entspricht einer geometrischen Tangente (Abbildung 4, links): Selbst wenn die globale Entscheidungsgrenze eines Ensembles oder neuronalen Netzes stark gekrümmt ist, läßt sie sich **in einer kleinen Nachbarschaft rund um den einzelnen Punkt $x^*$** durch eine einfache Gerade annähern! LIME geht dabei in drei Schritten vor:
1. **Künstliche Nachbarn erzeugen (*Perturbation*):** Rund um unseren **Kreditantrag 21jähriger Berufsanfänger** würfelt LIME z. B. 500 leicht abgewandelte Nachbar-Anträge: Bei einigen Nachbarn bleibt Alter = 21 erhalten, während das Girokonto auf ≥ 200 DM wechselt; bei anderen ändert sich die Kreditlaufzeit oder der Wohnstatus (bei Texten blendet LIME analog einzelne Wörter aus, bei Bildern graut es kleine *Superpixel*-Flecken aus).
2. **Black-Box abfragen und nach Ähnlichkeit gewichten:** Das fertige Gradient-Boosting-Modell berechnet für alle 500 künstlichen Nachbarn die Ausfallwahrscheinlichkeit. Nachbarn, die dem Antrag sehr ähnlich sind, erhalten über eine Glockenkurve mit Nachbarschaftsbreite $\sigma$ ein hohes Gewicht; stark abweichende Nachbarn erhalten ein kleines Gewicht.
3. **Lokales lineares Ersatzmodell (*Surrogate Model*) fitten:** Auf diesen 500 gewichteten Nachbarpunkten paßt LIME eine einfache, regularisierte **Lineare Regression** an, deren Koeffizienten als lokale Erklärung ausgegeben werden [@ribeiro2016lime].

**Konkretes Zahlenexperiment am Kreditantrag 21jähriger Berufsanfänger (echtes Modellrisiko 56,8 %):** Führen wir exakt diese lokale LIME-Regression zweimal mit unterschiedlichem Zufalls-Seed und Nachbarschaftsradius $\sigma$ auf unserem Gradient-Boosting-Modell aus, beobachten wir sowohl den Nutzen als auch die systematische Schwäche des Verfahrens:
- **LIME-Lauf 1 (500 Zufallsnachbarn, enger Radius $\sigma = 2{,}2$):** Das lineare Ersatzmodell schätzt lokal 58,3 % Risiko (weicht also um +1,5 Prozentpunkte vom echten Modellwert 56,8 % ab!) und meldet als Top-Treiber: **1. Alter = 21 J. (+13,7 %)**, **2. Girokonto < 0 DM (+13,1 %)**, **3. Pünktliche Vorkredite (−11,4 %)**, **4. Wohnstatus = Miete (+6,5 %)**.
- **LIME-Lauf 2 (500 neue Zufallsnachbarn, etwas weiterer Radius $\sigma = 3{,}8$) für exakt denselben Antrag:** Das Ersatzmodell landet nun bei 55,0 % lokalem Risiko, und **Platz 1 und Platz 2 tauschen die Reihenfolge**: **1. Girokonto < 0 DM (+10,4 %)**, **2. Alter = 21 J. (+8,7 %, ein Sprung um fünf Prozentpunkte!)**, **3. Pünktliche Vorkredite (−8,4 %)**, und auf Platz 4 taucht plötzlich neu **Beschäftigungsdauer < 1 Jahr (−5,1 %)** auf!

**Wann ist LIME in der Praxis trotzdem sinnvoll, und wann nicht?**
- **Sinnvoll bis heute:** Wenn Sie ein fremdes Modell **nur von außen über eine geschlossene Schnittstelle (API)** abfragen können (ohne Zugriff auf Baumstrukturen oder Gradienten), insbesondere für schnelle Plausibilitätstests auf **Texten** (welche ausgeblendeten Wörter kippen die Klassifikation?) und **Bildern** (welche ausgegrauten Superpixel lassen die Klasse verschwinden, wie im Wolf-vs.-Husky-Schnee-Test [@ribeiro2016lime]).
- **Auf eigenen Tabellen- und Baum-Modellen überholt:** Bei einer rechtlich prüfbaren Kredit- oder Personalentscheidung darf sich die Begründung für denselben Antrag nicht ändern, nur weil der Zufallszahlengenerator neu gewürfelt hat oder $\sigma$ minimal anders gewählt wurde [@molnar2025iml]. Zudem addieren sich LIME-Gewichte nicht exakt zur echten Modellprognose auf (58,3 % bzw. 55,0 % statt 56,8 %). Genau diese beiden Lücken schließt **SHAP**.

:::slides-only{minutes="2.5" subtitle="Lokale Einzelfallerklärung durch künstliche Nachbarschaft"}
### LIME (Ribeiro et al., 2016): Komplexe Modelle lokal durch eine Gerade annähern
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Das 3-Schritte-Prinzip am Einzelfall <em>x</em><sup>*</sup> [@ribeiro2016lime]</strong>
<ol>
<li><strong>Künstliche Nachbarn würfeln:</strong> Erzeuge 500 leicht veränderte Varianten rund um Antrag <em>x</em><sup>*</sup> (bzw. Wörter / Bild-Superpixel ausblenden).</li>
<li><strong>Black-Box abfragen &amp; gewichten:</strong> Hole Modellprognosen für alle Nachbarn; Punkte nahe an <em>x</em><sup>*</sup> zählen stark, ferne schwach.</li>
<li><strong>Lokale Gerade fitten:</strong> Trainiere auf den gewichteten Nachbarn eine einfache lineare Gleichung (Tangente).</li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Stärken &amp; Grenzen in der Praxis [@molnar2025iml]</strong>
<ul style="list-style:none;padding-left:0;margin-left:0;">
<li><strong>+ Reine Black-Box-API genügt:</strong> Funktioniert ohne Blick ins Innere, nützlich für Wort- und Bild-Superpixel-Tests.</li>
<li><strong>− Radius- &amp; Zufallsschwankung:</strong> Beim <strong>Kreditantrag 21jähriger Berufsanfänger</strong> springt Alter = 21 je nach Radius σ von +13,7 % auf +8,7 %!</li>
<li><strong>− Keine exakte Summe:</strong> Ersatzgerade trifft die echte Prognose (56,8 %) nur näherungsweise.</li>
</ul>
</div>
</div>
</div>

> **Praxis-Einordnung:** LIME eignet sich gut für schnelle Tests an geschlossenen Text- und Bild-APIs; auf eigenen **tabellarischen und baumbasierten Modellen** wird heute **`TreeSHAP`** [@lundberg2020treeshap] bevorzugt, weil es exakt und ohne Zufallsschwankung rechnet.
<!-- notes -->
Das geometrische Bild der Tangente macht LIME sofort anschaulich: Die Erde ist global eine Kugel, aber Ihr Sportplatz vor der Haustür läßt sich lokal gut durch eine Ebene beschreiben, solange Sie den Radius nicht auf einen ganzen Kontinent ausdehnen!
:::

#### 2. SHAP (*SHapley Additive exPlanations*): Spieltheoretisch exakte Beitragsrechnung

Stellen Sie sich vor, ein Team aus drei Personen erwirtschaftet gemeinsam einen Projektgewinn, wobei sich ihre Fähigkeiten gegenseitig verstärken. Wie teilt man den Gesamtgewinn **eindeutig und fair** auf die einzelnen Teammitglieder auf? Dieses Grundproblem der kooperativen Spieltheorie löste der spätere Wirtschaftsnobelpreisträger **Lloyd S. Shapley** bereits **1953** [@shapley1953value]. **Erik Štrumbelj und Igor Kononenko (2010 / 2014)** übertrugen Shapleys Lösung auf Vorhersagen von Machine-Learning-Modellen [@strumbelj2014shapley]. **Scott M. Lundberg und Su-In Lee (NeurIPS 2017)** vereinheitlichten den Ansatz zum Rahmenwerk **SHAP** (inklusive des modellagnostischen `KernelSHAP`) [@lundberg2017shap], und **Scott M. Lundberg, Gabriel Erion, Su-In Lee und Kollegen (2020, *Nature Machine Intelligence*)** entwickelten daraus den schnellen, exakten Baum-Algorithmus **`TreeSHAP`** [@lundberg2020treeshap].

Übersetzen wir dieses spieltheoretische Prinzip Schritt für Schritt in unser Kreditmodell:
- **Wer sind die „Spieler“?** Die $p = 18$ Eingabemerkmale eines konkreten Antrags (Alter = 21 J., Girokonto < 0 DM, Laufzeit = 18 Mon., …).
- **Was ist das durchschnittliche Basisrisiko $\phi_0$ (26,1 %)?** Bevor das Modell auch nur ein einziges Merkmal eines neuen Antragstellers kennt, lautet sein neutraler Startwert der **Durchschnitt aller Modellvorhersagen über sämtliche 750 Trainingsanträge**: $\phi_0 = \mathbb{E}[f(X)] = \frac{1}{750}\sum_{i=1}^{750} f(x_i) = \mathbf{26{,}1\,\%}$ (dieser Wert liegt nahe an der allgemeinen Ausfallquote im Trainingsbestand).
- **Warum spricht die Spieltheorie vom zu verteilenden „Gewinn“ (+30,7 Prozentpunkte)?** In Shapleys ursprünglichem Wirtschaftsspiel von 1953 erwirtschaftet ein Team gemeinsam z. B. 56.800 €, während ohne Zusammenarbeit nur ein Grundbetrag von 26.100 € entstünde; fair aufzuteilen ist also der gemeinsam erzeugte **Mehrbetrag von +30.700 €**. Übertragen auf Machine Learning meint „Gewinn“ **keinen Geldbetrag**, sondern rein rechnerisch die **zu erklärende Vorhersage-Differenz** zwischen der konkreten Einzelprognose ($f(x_4) = \mathbf{56{,}8\,\%}$) und dem allgemeinen Basisrisiko ($\phi_0 = \mathbf{26{,}1\,\%}$), hier also exakt **+30,7 Prozentpunkte**! Manche Merkmale beim **Kreditantrag 21jähriger Berufsanfänger** treiben diese Differenz nach oben (positives Vorzeichen), andere senken sie ab (negatives Vorzeichen); in Summe ergeben alle 18 Einzelbeiträge exakt +30,7 Prozentpunkte.
- **Wie mißt SHAP den Beitrag $\phi_j(x_i)$ eines einzelnen Merkmals?** SHAP betrachtet sämtliche möglichen Teilgruppen (*Koalitionen*) der übrigen Merkmale und fragt jedesmal: *Um wieviel verschiebt sich die erwartete Modellprognose, wenn Merkmal $j$ mit seinem konkreten Personenwert neu zu dieser Teilgruppe hinzukommt?* Der gewichtete Durchschnitt dieser Differenz über alle Beitritts-Reihenfolgen ist der **SHAP-Wert $\phi_j(x_i)$** [@shapley1953value; @lundberg2017shap].

Als **einziges** additives Verfahren erfüllt diese Aufteilung gleichzeitig vier mathematische Qualitätsgarantien (Axiome [@shapley1953value; @lundberg2017shap]):
1. **Lokale Genauigkeit (*Summengarantie*):** Basiswert plus alle $p$ SHAP-Beiträge ergeben **exakt und ohne Rundungsfehler** die Modellvorhersage:
   $$f(x_i) = \phi_0 + \sum_{j=1}^{p} \phi_j(x_i)$$
2. **Null-Spieler:** Ein Merkmal, das die Modellausgabe in keiner Kombination verändert, erhält garantiert $\phi_j = 0$.
3. **Symmetrie:** Zwei Merkmale, die in allen Kombinationen identisch wirken, erhalten exakt denselben SHAP-Wert.
4. **Konsistenz (*Monotonie*):** Verändert man ein Modell so, daß der Zusatzbeitrag eines Merkmals in jeder Kombination gleich bleibt oder wächst, kann sein SHAP-Wert niemals sinken.

:::slides-only{minutes="3.0" subtitle="Eindeutige und lückenlose Aufteilung jeder Einzelvorhersage"}
### SHAP: Spieltheoretisch faire Aufteilung jeder Einzelvorhersage
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Beispiel: Kreditantrag 21jähriger Berufsanfänger [@lundberg2017shap]</strong>
<ul>
<li><strong>Profil (<code>X_test[4]</code>):</strong> 21 J., 1.049 DM Kredit, 18 Mon. Laufzeit, Girokonto im Minus (zahlte real pünktlich zurück!).</li>
<li><strong>Basisrisiko φ<sub>0</sub> = 26,1 % → Prognose 56,8 %:</strong> Modell schätzt sein Ausfallrisiko um <strong>+30,7 %-Punkte</strong> über dem Schnitt aller Kunden ein (Ablehnung).</li>
<li><strong>Faire Aufteilung:</strong> SHAP verteilt diese +30,7 %-Punkte über alle Merkmals-Kombinationen auf die 18 Antragsfelder.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Drei Garantien gegenüber LIME [@shapley1953value; @lundberg2020treeshap]</strong>
<ol>
<li><strong>Exakte Summe:</strong> Basiswert + Summe aller SHAP-Werte = Modellprognose (auf 6 Nachkommastellen exakt!).</li>
<li><strong>Reproduzierbar:</strong> Kein Zufallsradius σ; derselbe Antrag erhält immer exakt dieselbe Begründung.</li>
<li><strong>Schnell auf Bäumen:</strong> <code>TreeSHAP</code> [@lundberg2020treeshap] berechnet exakte Werte für Ensembles in Millisekunden.</li>
</ol>
</div>
</div>
</div>

> **Leseregel für SHAP-Werte:** Das **Vorzeichen** zeigt die Richtung (+ treibt das Ausfallrisiko nach oben, − senkt es), der **Zahlenwert** die Stärke in Prozentpunkten!
<!-- notes -->
Die Team-Rechnung sitzt sofort: Zwischen dem Durchschnitt aller Kunden (26,1 %) und unserem konkreten Antrag (56,8 %) liegen genau +30,7 Prozentpunkte. SHAP verteilt diese +30,7 Punkte ohne einen einzigen fehlenden Zehntelprozentpunkt auf die 18 Antragsfelder.
:::

Prüfen wir das Ergebnis in Abbildung 4 (rechts) am **`TreeSHAP`-Waterfall-Plot** für unseren **Kreditantrag 21jähriger Berufsanfänger**: Vom Basisrisiko **26,1 %** schieben vor allem **Alter = 21 J. (+13,2 %)**, **Girokonto < 0 DM (+12,8 %)**, **Wohnstatus = Miete (+4,6 %)**, **Sparguthaben < 100 DM (+4,4 %)** und **Kreditlaufzeit = 18 Mon. (+3,9 %)** das Risiko nach oben, während **pünktlich bediente frühere Fremdkredite** (in der UCI-Originalkodierung historisch mit `A34` / `kritisches_konto` bezeichnet) das Risiko um **−8,6 %** senken. In Summe landen wir ohne jede Abweichung exakt bei **56,8 %** (auf allen 250 Testfällen beträgt der maximale Summenfehler 0,000000!).

:::slides-and-book{minutes="3.0" subtitle="Einzelfall-Erklärung auf echten Kreditdaten" title="LIME-Tangente vs. exakter TreeSHAP-Waterfall am realen Kreditantrag"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/09-lime-vs-shap-mechanik.png" alt="Gegenüberstellung in zwei Panels: Links 1. LIME auf einer nichtlinearen 2D-Entscheidungsgrenze mit dem erklärten Sternpunkt x*, lokal gewichteten Nachbarpunkten und zwei stark gegeneinander verkippten linearen Ersatzgeraden je nach Radius sigma (0,19 vs. 0,58); Rechts 2. Exakter TreeSHAP-Waterfall für den Kreditantrag 21jähriger Berufsanfänger aus UCI German Credit: Start beim Basiswert E(f(X)) = 26,1 %, Alter = 21 J. (+13,2 %), Girokonto < 0 DM (+12,8 %), pünktliche Kredithistorie (−8,6 %), Miete (+4,6 %), Sparguthaben < 100 DM (+4,4 %), Laufzeit 18 Mon. (+3,9 %), übrige 12 Merkmale (+0,3 %) bis zum Endwert f(x) = 56,8 % -> Abgelehnt" />
<span class="ml-caption"><strong>Abbildung 4:</strong> Links die lokale Tangenten-Näherung von <strong>LIME</strong> [@ribeiro2016lime] samt Empfindlichkeit gegenüber dem Nachbarschaftsradius σ; rechts der exakte <code>TreeSHAP</code>-Waterfall [@lundberg2020treeshap] für den <strong>Kreditantrag 21jähriger Berufsanfänger</strong> (<code>X_test[4]</code>) aus dem <strong>UCI German Credit Datensatz</strong> [@hofmann1994germancredit].</span>
</div>

> **Konkretes Ableseergebnis (26,1 % → 56,8 %):** Sachbearbeiter und Antragsteller erkennen sofort die ausschlaggebenden Merkmalsausprägungen: **Alter = 21 J. (+13,2 %)**, **Girokonto < 0 DM (+12,8 %)** und **Wohnstatus = Miete (+4,6 %)** drücken das Risiko über die 50-%-Schwelle, obwohl **pünktlich bediente Vorkredite (−8,6 %)** dagegenhalten.
<!-- notes -->
Beachten Sie rechts im Waterfall-Plot das Zusammenspiel: Weder das junge Alter allein (26,1 + 13,2 = 39,3 %) noch das überzogene Girokonto allein (26,1 + 12,8 = 38,9 %) hätte den Antrag über die 50-%-Ablehnungsschwelle gedrückt; erst die Kombination beider Ausprägungen führt zu 56,8 %.
:::

:::vertiefung{title="Mathematische & technische Vertiefung 1: Die Shapley-Formel an einem konkreten 2-Merkmale-Beispiel von Hand durchgerechnet"}
Wie berechnet die Shapley-Formel einen fairen Beitrag, wenn zwei Merkmale nichtlinear zusammenwirken? Sei $P = \{1, \dots, p\}$ die Menge aller Merkmale und $v(S)$ die erwartete Modellvorhersage, wenn **nur die Merkmale in der Teilmenge $S \subseteq P$** für Person $x$ bekannt sind (über unbekannte Merkmale außerhalb von $S$ wird gemittelt). Dann lautet die Formel von **Lloyd Shapley (1953)** [@shapley1953value; @lundberg2017shap]:

$$\phi_j(x) = \sum_{S \subseteq P \setminus \{j\}} \frac{|S|!\,(p - |S| - 1)!}{p!}\,\Bigl(v\bigl(S \cup \{j\}\bigr) - v(S)\Bigr)$$

**Konkretes Rechenbeispiel mit $p = 2$ Merkmalen (A = Girokonto < 0 DM, B = Alter 21 J.):**
- Ohne bekannte Antragsmerkmale ($S = \emptyset$) liegt das Basisrisiko bei $v(\emptyset) = \mathbf{26\,\%}$.
- Kennt das Modell nur A, steigt die Prognose auf $v(\{A\}) = \mathbf{40\,\%}$ (+14 Punkte); kennt es nur B, steigt sie auf $v(\{B\}) = \mathbf{38\,\%}$ (+12 Punkte).
- Treten **beide gemeinsam** auf ($S = \{A, B\}$), verstärken sie sich im Baum-Ensemble nichtlinear auf $v(\{A, B\}) = \mathbf{58\,\%}$ (also $+6\,\%$ zusätzlicher Synergie-Effekt!).
- Es gibt $2! = 2$ mögliche Beitritts-Reihenfolgen ins Team:
  1. Reihenfolge *(erst A, dann B)*: A bringt $40 - 26 = +14\,\%$; B bringt beim Hinzukommen $58 - 40 = +18\,\%$.
  2. Reihenfolge *(erst B, dann A)*: B bringt $38 - 26 = +12\,\%$; A bringt beim Hinzukommen $58 - 38 = +20\,\%$.
- **Mittelwert über beide Reihenfolgen:** $\phi_A = \frac{14 + 20}{2} = \mathbf{+17\,\%}$ und $\phi_B = \frac{18 + 12}{2} = \mathbf{+15\,\%}$. Der nichtlineare Synergie-Effekt von $+6\,\%$ wird exakt hälftig ($+3\,\%$ je Merkmal) aufgeteilt, und $\phi_0 + \phi_A + \phi_B = 26 + 17 + 15 = \mathbf{58\,\%}$ ergibt ohne Rest die Modellvorhersage!
- **Rechenaufwand in der Praxis:** Beim allgemeinen modellagnostischen `KernelSHAP` wächst die Zahl der Teilmengen $S$ mit $2^p$ (bei $p = 30$ über eine Milliarde Teilmengen, weshalb dort Stichproben gezogen werden [@strumbelj2014shapley; @lundberg2017shap]). Für Entscheidungsbäume, Random Forests und Gradient Boosting nutzt **`TreeSHAP`** dagegen direkt die Verzweigungsstruktur der Bäume und berechnet die **exakten** Shapley-Werte in polynomieller Zeit $\mathcal{O}(T L D^2)$ binnen Millisekunden (**Lundberg et al., 2020** [@lundberg2020treeshap]; Formelübersicht auch in **Anhang B**).
:::

#### Vom Einzelfall zum Gesamtmodell: SHAP-Beeswarm & Kontrafaktische Erklärung

Ein einzelner Waterfall-Plot (Abbildung 4, rechts) erklärt jeweils nur **einen** Antrag. Berechnen wir die lokalen `TreeSHAP`-Werte jedoch für **alle 250 ungesehenen Testanträge** unseres Kreditdatensatzes und tragen sie gemeinsam auf, entsteht aus 250 Einzelerklärungen ein vollständiges Röntgenbild des Gesamtmodells (**Abbildung 5** [@lundberg2020treeshap]). Im Unterschied zu einer einfachen Wichtigkeits-Rangliste zeigt diese Darstellung nicht nur, *wie stark* ein Merkmal im Durchschnitt wirkt, sondern zugleich, *in welche Richtung* hohe oder niedrige Merkmalswerte die Risikoschätzung verschieben:

:::slides-and-book{minutes="2.5" subtitle="Lokale Punkte zur globalen Gesamtsicht bündeln" title="Vom Einzelfall zum Gesamtmodell: SHAP-Beeswarm & Kontrafaktische Erklärung"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/09-shap-beeswarm-german-credit.png" alt="Zweiteilige TreeSHAP-Gesamtauswertung über alle 250 Testanträge von UCI German Credit: Links 1. Globale Stärke als Balkendiagramm des mittleren absoluten Beitrags mean(|SHAP|) in Prozentpunkten (Girokonto-Saldo 9,0 %, Kreditlaufzeit 6,0 %, Kredithöhe 5,3 %, Sparguthaben 4,3 %, Verwendungszweck 4,0 %, Kredithistorie 3,2 %, Alter 3,0 %, Beschäftigungsdauer 2,6 %); Rechts 2. SHAP-Beeswarm-Punktwolke je Merkmal mit Farbskala von Blau (niedriger Wert / Kat. A) bis Bernstein (hoher Wert / Kat. B), die Richtung und Streuung für jeden einzelnen Testfall sichtbar macht" />
<span class="ml-caption"><strong>Abbildung 5:</strong> Globale <code>TreeSHAP</code>-Auswertung [@lundberg2020treeshap] über alle 250 Testanträge des <strong>UCI German Credit Datensatzes</strong> [@hofmann1994germancredit]: Links die mittlere Stärke mean(|φ<sub>j</sub>|), rechts der <strong>Beeswarm-Plot</strong>, der Stärke, Vorzeichen (links der Null-Linie risikosenkend, rechts risikoerhöhend) und Merkmalsausprägung (Blau = niedrig, Bernstein = hoch) aller 250 Einzelfälle vereint.</span>
</div>

> **Zusammenspiel von SHAP und Kontrafaktum [@wachter2017counterfactual]:** SHAP erklärt rückblickend *„Warum schätzt das Modell meine **Kreditausfall-Wahrscheinlichkeit** auf 56,8 % (Ablehnung)?“*; die **kontrafaktische Erklärung** zeigt konkret *„Mit 12 statt 18 Monaten Laufzeit sinkt das geschätzte Ausfallrisiko auf 31,4 % (unter $\tau = 50\,\%$ → Zusage)“*.
<!-- notes -->
Im rechten Beeswarm-Plot lohnt sich der direkte Zeilenvergleich: Bei der Kreditlaufzeit (Zeile 2) liegen bernsteinfarbene Punkte (lange Laufzeit) rechts im risikoerhöhenden Bereich; beim Alter (Zeile 7) liegen dagegen blaue Punkte (junges Alter) rechts der Null-Linie!
:::

Lesen wir die beiden Diagrammhälften von Abbildung 5 Schritt für Schritt:
1. **Linkes Balkendiagramm (Globale Stärke $\text{mean}(|\phi_j|)$):** Für jedes Merkmal werden die Beträge aller 250 SHAP-Werte gemittelt. Man erkennt auf einen Blick die durchschnittliche Einflußstärke ohne Vorzeichen (Girokonto-Saldo führt mit 9,0 Prozentpunkten vor Kreditlaufzeit mit 6,0 % und Kredithöhe mit 5,3 %), sieht links allein aber noch nicht, *welche Ausprägung* das Ausfallrisiko erhöht oder senkt.
2. **Rechte Punktwolke (SHAP-Beeswarm):** Jede Zeile enthält 250 einzelne Punkte (je einen pro Testantrag; stapeln sich viele Anträge an derselben Stelle, wölbt sich die Punktwolke wie ein Bienenschwarm nach oben und unten). Die senkrechte **Null-Linie (0 %)** trennt Beiträge, die das geschätzte Kreditausfall-Risiko **senken** (links, negativ), von Beiträgen, die das Ausfallrisiko **erhöhen** (rechts, positiv).
3. **Farbskala (Blau bis Bernstein):** Die Farbe zeigt den *Merkmalswert* des jeweiligen Antrags an (Blau = kleiner Zahlenwert wie kurze Laufzeit oder junges Alter; Bernstein = großer Zahlenwert wie lange Laufzeit oder höheres Alter).
4. **Konkretes Ablesebeispiel an zwei Zeilen:** Bei der Kreditlaufzeit (Zeile 2) liegen die **bernsteinfarbenen Punkte** (lange Laufzeiten) weit rechts im risikoerhöhenden Bereich; beim Alter (Zeile 7) ist es genau umgekehrt: Dort liegen die **blauen Punkte** (niedriges Alter = junge Berufsanfänger) rechts der Null-Linie und erhöhen das vom Modell geschätzte Ausfallrisiko!

#### 3. Kontrafaktische Erklärungen (*Counterfactual Explanations*, Wachter et al. 2018 [@wachter2017counterfactual])

Während SHAP rückblickend aufschlüsselt, *wie die geschätzte Ausfallwahrscheinlichkeit von 56,8 % zustande kam*, stellt ein abgelehnter Kunde im Alltag sofort eine vorwärtsgerichtete Anschlußfrage: **„Was müßte sich an meinem Antrag konkret ändern, damit ich den Kredit bewilligt bekomme?“**

Genau diese Frage beantwortet eine **kontrafaktische Erklärung** (*Was-wäre-wenn-Erklärung* nach **Sandra Wachter, Brent Mittelstadt und Chris Russell, 2018** [@wachter2017counterfactual]): Sie sucht einen möglichst nahe gelegenen Nachbarpunkt $x'$, der sich vom ursprünglichen Antrag $x$ in **so wenigen Merkmalen wie möglich** unterscheidet, die Modellvorhersage aber unter die Entscheidungsschwelle $\tau = 0{,}50$ senkt ($f(x') < \tau$). In der Praxis ist dabei die Unterscheidung zwischen **veränderbaren (*actionable*)** und **unveränderbaren (*immutable / non-actionable*)** Merkmalen entscheidend [@wachter2017counterfactual; @molnar2025iml]:

| Geprüfte Änderung am **Kreditantrag 21jähriger Berufsanfänger** (`X_test[4]`: 1.049&nbsp;DM, 18&nbsp;Mon., Girokonto < 0&nbsp;DM) | Neues Modell-Risiko $f(x')$ | Neue Entscheidung | Für den Antragsteller praktisch umsetzbar? |
|---|---|---|---|
| *Unverändert (Alter = 21&nbsp;J., Girokonto < 0&nbsp;DM, Laufzeit = 18&nbsp;Mon.)* | **56,8&nbsp;%** | Abgelehnt | Ausgangszustand (zahlte real pünktlich zurück) |
| *Nur Alter von 21 auf 30&nbsp;Jahre setzen* | 49,7&nbsp;% | Bewilligt (< 50&nbsp;%) | **Nein (*unveränderbar*):** Das Alter einer Person kann nicht geändert werden; als Ratschlag völlig unbrauchbar! |
| **Option A:** Girokonto vor Antragstellung auf **≥ 200&nbsp;DM** ausgleichen | **46,5&nbsp;%** | **Bewilligt (< 50&nbsp;%)** | **Ja (*umsetzbar*):** z. B. warten bis nach erstem Gehaltseingang |
| **Option B:** Kreditlaufzeit von 18 auf **12&nbsp;Monate** verkürzen | **31,4&nbsp;%** | **Bewilligt (< 50&nbsp;%)** | **Ja (*umsetzbar*):** höhere Monatsrate bei kürzerer Bindung |
| **Option A + B kombiniert** (Girokonto ≥ 200&nbsp;DM **und** 12&nbsp;Monate Laufzeit) | **23,2&nbsp;%** | **Klare Direktzusage** | **Ja (*umsetzbar*):** senkt das geschätzte Ausfallrisiko um mehr als die Hälfte |

Ein gutes kontrafaktisches System hält unveränderbare Merkmale wie Alter oder bisherige Kredithistorie bei der Suche fest eingefroren und schlägt Betroffenen ausschließlich **realistische, selbst beeinflußbare Handlungsoptionen** wie Option A oder Option B vor [@wachter2017counterfactual].

In Python umfaßt ein vollständiges `TreeSHAP`-Audit inklusive Prüfung der lokalen Summengarantie nur wenige Zeilen:

```python
import numpy as np
import shap

# 1. Exakten TreeExplainer für das trainierte Gradient-Boosting-Modell anlegen
explainer = shap.TreeExplainer(
    gb_pipeline.named_steps["clf"],
    X_train_encoded,
    model_output="probability",  # Beiträge direkt in Prozentpunkten statt Logits!
)

# 2. SHAP-Werte für alle ungesehenen Testanträge berechnen
shap_values = explainer.shap_values(X_test_encoded)
base_risk = float(np.mean(explainer.expected_value))

# 3. Summenprobe (Lokale Genauigkeit): Basiswert + Summe aller SHAP-Werte == Modellprognose
p_pred = gb_pipeline.predict_proba(X_test)[:, 1]
assert np.allclose(base_risk + shap_values.sum(axis=1), p_pred, atol=1e-5)
```

Der Parameter `model_output="probability"` ist für Berichte an Fachabteilungen besonders wichtig: Ohne ihn gibt `TreeExplainer` Beiträge bei Gradient Boosting in schwer deutbaren **Log-Odds (Logits, Vorlesung 05)** aus; mit der Hintergrundstichprobe `X_train_encoded` rechnet SHAP jeden Einzelbeitrag direkt in **Prozentpunkte** um, deren Summe die letzte Zeile exakt gegen `predict_proba` verifiziert.

#### 4. Pflicht-Warnung für jede Praxis-Präsentation: SHAP $\neq$ Kausalität!

So klar SHAP-Grafiken sind, so häufig werden sie in Projektberichten falsch als Kausalbeweis gedeutet [@molnar2025iml]:
1. **SHAP beschreibt die Rechenlogik des Modells, nicht Ursache und Wirkung in der Welt:** Lernt ein Krankenhausmodell, daß Patienten mit einem bestimmten Intensivstations-Medikament häufiger versterben (weil überhaupt nur Schwerstkranke dieses Notfallmedikament erhalten!), bekommt das Medikament einen stark positiven Risiko-SHAP-Wert. Das Medikament wegzulassen wäre fatal: Es ist ein **Schweregrad-Anzeiger (*Confounder*, Vorlesung 02)**, keine Schadensursache! Ebenso bedeutet ein positiver Risiko-SHAP-Wert bei 36 Monaten Kreditlaufzeit nicht, daß eine Bank ihre Ausfälle halbiert, wenn sie alle Kunden zwangsweise in 12-Monats-Verträge drängt (wodurch die Monatsrate verdreifacht würde und viele Kunden erst recht zahlungsunfähig würden!).
2. **Stark korrelierte Spalten teilen sich die Wichtigkeit:** Enthält eine Tabelle sowohl Monatseinkommen als auch Jahreseinkommen, verteilt ein Baum-Ensemble den Effekt auf beide Spalten oder nutzt überwiegend eine davon. Ein kleiner SHAP-Wert heißt nur *„dieses Modell hat die Spalte kaum genutzt“*, nicht *„die Größe ist in der Realität bedeutungslos“*.
3. **Unplausible Merkmalskombinationen bei unabhängiger Störung:** Modellagnostische Verfahren (`KernelSHAP`, `LIME`, Permutation Importance) mischen Spaltenwerte teils unabhängig voneinander und befragen das Modell dadurch an realitätsfernen „Geisterpunkten“ wie 19 Jahre alt kombiniert mit ≥ 7 Jahren Beschäftigungsdauer [@molnar2025iml].

:::slides-only{minutes="2.5" subtitle="Drei typische Denkfehler bei der Interpretation von XAI-Grafiken"}
### Wichtige Grenze: SHAP erklärt das *Modell*, niemals automatisch die *Kausalität*!
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Keine Ursache-Wirkungs-Aussage (VL 02)</strong>
<ul>
<li><strong>Beispiel Klinik:</strong> Ein Notfall-Medikament hat einen hohen Risiko-SHAP-Wert, weil nur Schwerkranke es erhalten.</li>
<li><strong>Beispiel Kredit:</strong> Kunden pauschal von 36 auf 12 Monate Laufzeit zu zwingen verdreifacht die Monatsrate und kann Ausfälle sogar <em>erhöhen</em>!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Korrelation &amp; unplausible Paare [@molnar2025iml]</strong>
<ul>
<li><strong>Geteilte Beiträge:</strong> Zwei eng korrelierte Spalten (z. B. Monats- &amp; Jahreseinkommen) teilen sich den SHAP-Effekt auf.</li>
<li><strong>Künstliche Testpunkte:</strong> Unabhängiges Mischen prüft teils unmögliche Kombinationen (19 Jahre alt + 10 Jahre Berufserfahrung).</li>
</ul>
</div>
</div>
</div>

> **Kommunikationsregel:** Schreiben Sie niemals *„Merkmal $X$ verursacht +13 % Risiko“*, sondern stets präzise *„**Für das vorliegende Modell** verschiebt Merkmal $X$ die Risikoschätzung um +13 Prozentpunkte“*!
<!-- notes -->
Dieser eine Satz Unterschied in der Formulierung trennt saubere Datenwissenschaft von gefährlicher Fehlberatung in Medizin, Personalwesen und Finanzwirtschaft.
:::

---

:::slides-only{layout="section" minutes="0.5"}
# 2b. Visuelles XAI für Bildnetze
## Feature Maps, Sanity-Checks & Grad-CAM in PyTorch
:::

### Visuelles XAI für tiefe Bildnetze: Feature Maps, Sanity-Check und Grad-CAM

Wechseln wir nun von der 18-Spalten-Kredittabelle zu unserem Mikroskopbild aus **[Vorlesung 08](/08-computer-vision-cnn/)** mit $224 \times 224 \times 3 = 150.528$ Farbkanal-Werten: Ein SHAP-Waterfall über 150.528 Einzelpixel wäre völlig unlesbar. Für **Convolutional Neural Networks (CNNs)** brauchen wir Erklärungen in Form einer **zweidimensionalen Aufmerksamkeits-Karte (*Heatmap*)**, die direkt auf dem Originalbild markiert, welche Bildregion die Klassenvorhersage ausgelöst hat. Betrachten wir die drei Entwicklungsstufen auf dem Weg dorthin:

#### 1. Blick in die Zwischenschichten: Reine Feature Maps (früh vs. mittel vs. tief)

**Was ist eine Feature Map, und wie funktioniert ihre Visualisierung?** Jede Faltungsschicht eines CNNs schiebt eine feste Zahl gelernter Filter über das Eingabebild; das zweidimensionale Ausgangsbild eines einzelnen Filters nach Faltung und `ReLU` heißt **Feature Map (*Merkmalskarte*)** (helle Pixel bedeuten: dieser Filter schlägt an dieser Stelle stark an). Um Feature Maps sichtbar zu machen, genügt ein reiner **Vorwärtsdurchlauf** ohne Rückwärts-Gradienten: In PyTorch greift man mit `register_forward_hook` direkt die Ausgabematrix einer Zwischenschicht ab (vgl. die CNN-Röntgenblick-Demo `08_cnn_layer_xray` in Vorlesung 08).

Schicken wir eine infizierte Blutzelle (224 × 224 Pixel) durch unser `MobileNetV2`, zeigt sich ein grundlegendes Dilemma zwischen Ortsauflösung und Bedeutungsgehalt:
- **Frühe Faltungsschicht (`features[1]`, 112 × 112 Pixel, 16 Kanäle, Abbildung 6, Panel 2 & 3):** Die Karten zeichnen gestochen scharf Zellrand und Farbkontrast des Parasitenflecks. Doch eine frühe Schicht weiß noch nicht, ob diese Kante zur Diagnose *„Infiziert“* beiträgt oder später verworfen wird.
- **Mittlere Faltungsschicht (`features[6]`, 28 × 28 Pixel, 32 Kanäle):** Die Filter fassen erste Zell- und Fleckentexturen zusammen, bleiben aber ebenfalls noch unbewertet bezüglich der Endklasse.
- **Tiefe Faltungsschicht (`features[-1]`, 7 × 7 Felder, 1.280 Kanäle, Abbildung 6, Panel 4):** Kurz vor dem Klassifikator steckt zwar das hohe semantische Klassenwissen, aber niemand kann aus 1.280 winzigen 7×7-Klötzchenbildern mit bloßem Auge ablesen, *welche* dieser 1.280 Karten für das Urteil *„Infiziert“* den Ausschlag gaben.

#### 2. Pixel-Saliency und warum ein Sanity-Check (Zufallstest) Pflicht ist

**Was ist Pixel-Saliency, und wie funktioniert sie?** Statt rohe Zwischenkarten zu betrachten, fragt **Vanilla Pixel-Saliency** gezielt nach der Wirkung einzelner Eingabepixel auf die Zielklasse $c$: Auf Basis der bereits in den 1970er Jahren für nichtlineare Systeme entwickelten **Gradienten-Sensitivitätsanalyse** (**Linnainmaa, 1970/1976** [@linnainmaa1976autodiff]; **Werbos, 1974** [@werbos1974backprop]) berechnet man per Backpropagation (**Vorlesung 07**) die partielle Ableitung des Klassenscores $y^c$ bis zurück auf jedes einzelne Eingabepixel (**Simonyan et al., 2014** [@simonyan2014saliency]: $\left|\partial y^c / \partial x_{u,v}\right|$). Pixel mit großer Ableitung verändern den Score am stärksten. Weil rohe Pixel-Ableitungen bei tiefen Netzen stark verrauschte Punktwolken liefern (Abbildung 6, Panel 5), wurden optisch gestochen scharfe Abwandlungen wie **Guided Backpropagation** (**Springenberg et al., 2015** [@springenberg2015guided]) sehr populär, die beim Rückwärtsdurchlauf an jeder `ReLU`-Schicht negative Gradienten ausblenden.

Im Jahr **2018** stellten **Julius Adebayo, Ian Goodfellow, Moritz Hardt, Been Kim und Kollegen** auf der NeurIPS jedoch eine grundlegende Prüffrage (**Sanity-Check für Erklärverfahren** [@adebayo2018sanity]):
> **Was ist ein Sanity-Check (Zufallstest)?** Ein Erklärverfahren soll sichtbar machen, *was das Modell aus den Trainingsdaten gelernt hat*. Löscht man sämtliches gelernte Wissen eines Netzes, indem man alle seine Gewichte durch **reine Zufallszahlen** ersetzt (so daß das Netz nur noch blind rät!), **muß** sich auch die Erklärungs-Heatmap grundlegend verändern und ihren Fokus auf das Zielobjekt verlieren.

Das Ergebnis dieses Zufallstests auf unserer Malaria-Zelle ist ein Lehrstück wissenschaftlicher Skepsis (Abbildung 6, untere Reihe): Obwohl das Zufallsnetz in **Panel 6** noch kein einziges Trainingsbild gesehen hat, zeichnet **Guided Backpropagation** trotzdem gestochen scharf den Umriß der Blutzelle nach! Warum? Weil das doppelte Abschneiden negativer Werte im Vorwärts- und Rückwärtsdurchlauf mathematisch fast wie ein **datenunabhängiger Sobel-Kantenfilter** aus Vorlesung 08 wirkt: Die Grafik sieht für das menschliche Auge beeindruckend präzise aus, spiegelt aber weitgehend die Kanten des Eingabebildes wider statt der tatsächlichen Entscheidungslogik des Modells [@adebayo2018sanity]! **Grad-CAM** besteht genau diesen Zufallstest dagegen sauber: Auf dem trainierten Netz trifft es gezielt den Parasiten im Zellinneren (Panel 7), auf dem Zufallsnetz verliert es diesen Fokus vollständig (Panel 8).

:::slides-and-book{minutes="3.0" subtitle="Warum frühe Filter unvollständig sind und scharfe Pixelkarten täuschen können" title="Frühe vs. tiefe Feature Maps & der Sanity-Check nach Adebayo et al. (2018)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/09-malaria-featuremaps-sanity.png" alt="Achtteilige PyTorch-Übersicht auf einer echten infizierten NIH-Blutzelle (224x224): Obere Reihe zeigt 1. Eingabebild mit violettem Parasit rechts, 2. und 3. scharfe frühe Feature Maps (112x112, Zellkontur und Farbkontrast) sowie 4. grobe tiefe Feature Map (7x7, abstrakt); Untere Reihe zeigt den Sanity-Check: 5. Rohe Pixel-Saliency auf trainiertem Netz (verrauscht), 6. Guided Backprop auf komplett zufälligem Netz (zeichnet trotzdem scharf den Zellrand nach!), 7. Grad-CAM auf trainiertem Phase-2-Netz (trifft präzise den Parasiten) und 8. Grad-CAM auf Zufalls-Netz (verliert den Fokus komplett, Sanity-Check bestanden)" />
<span class="ml-caption"><strong>Abbildung 6:</strong> Oben frühe (112×112) vs. tiefe (7×7) Feature Maps in <code>MobileNetV2</code>; unten der <strong>Sanity-Check</strong> [@adebayo2018sanity]: <code>Guided Backprop</code> [@springenberg2015guided] markiert selbst auf Zufallsgewichten scharfe Zellkanten (Panel 6), <code>Grad-CAM</code> [@selvaraju2017gradcam] besteht den Test (Panel 7 vs. 8).</span>
</div>

> **Warum dieser Zufallstest (*Sanity-Check*) [@adebayo2018sanity]?** Er prüft, ob eine Heatmap tatsächlich *gelerntes Modellwissen* zeigt oder bloß helle und dunkle Bildkanten nachzeichnet. Ersetzt man alle Netzgewichte durch **Zufallszahlen** (das Netz rät nur noch!), verliert **`Grad-CAM` sofort den Fokus auf den Parasiten** (Panel 7 → 8), während **`Guided Backprop` selbst im Zufallsnetz scharf den Zellrand markiert** (Panel 6: trügerischer Kantenfilter!).
<!-- notes -->
Panel 6 unten in der Mitte überzeugt im Hörsaal sofort: Dieses Netz würfelt mit reinen Zufallsgewichten, und trotzdem liefert Guided Backpropagation ein scheinbar kluges Kantenbild der Zelle! Genau deshalb prüfen wir Erklärverfahren auf Modelltreue statt nur auf hübsche Optik.
:::

#### 3. Funktionsprinzip von Grad-CAM (*Selvaraju et al., ICCV 2017* [@selvaraju2017gradcam])

Wie kombiniert **Grad-CAM** (*Gradient-weighted Class Activation Mapping*, **Selvaraju et al., 2017** [@selvaraju2017gradcam], als Verallgemeinerung von `CAM` nach **Zhou et al., 2016** [@zhou2016cam]) hohe semantische Klassenbedeutung mit räumlicher Ortsinformation? Es setzt exakt an der **allerletzten Faltungsschicht** des CNNs an (Abbildung 7), also an der letzten Stelle im Netz, an der die Daten noch als zweidimensionales Ortsraster $U \times V$ (z. B. 7 × 7 Felder über $K = 1.280$ Merkmalskarten $A^1, \dots, A^K$) vorliegen, bevor Global Average Pooling alle Ortskoordinaten zusammenfaßt:

1. **Schritt 1 (Vorwärtsdurchlauf zur Zielklasse $c$):** Wir schicken das Bild durch das CNN, merken uns die $K$ Merkmalskarten $A^1, \dots, A^K$ der letzten Faltungsschicht und lesen am Ausgang den unskalierten Klassen-Rohwert (**Logit $y^c$ *vor* Softmax**, z. B. für Klasse $c = \text{Infiziert}$) ab. *(Warum vor Softmax? Nach der Softmax-Normierung hängt eine Wahrscheinlichkeit von 99,9 % auch von den Nachbarklassen ab und hat eine fast flache Steigung nahe 0; der Roh-Logit $y^c$ mißt dagegen direkt die ungedämpfte Evidenz für Klasse $c$!)*
2. **Schritt 2 (Wichtigkeitsgewicht $\alpha_k^c$ je Merkmalskarte berechnen):** Wir berechnen per Backpropagation die partielle Ableitung $\frac{\partial y^c}{\partial A_{u,v}^k}$ des Klassenscores nach jedem Feld $(u, v)$ jeder Karte $A^k$ und bilden den Durchschnitt über alle $U \cdot V$ Rasterfelder (**Global Average Pooling der Gradienten**). Das liefert für jede der $K$ Karten genau eine Zahl $\alpha_k^c$: *Wie stark steigt der Score für „Infiziert“, wenn Merkmalskarte $k$ stärker feuert?*
3. **Schritt 3 (Gewichtete Summe, `ReLU`-Filter und Hochskalieren):** Wir multiplizieren jede Karte $A^k$ mit ihrem Gewicht $\alpha_k^c$, addieren alle $K$ Karten auf, schneiden negative Summenwerte mit `ReLU` bei 0 ab und skalieren die entstandene 7 × 7-Karte weich auf die Originalbildgröße 224 × 224 hoch [@selvaraju2017gradcam]:

$$
\alpha_k^c = \frac{1}{U \cdot V}\sum_{u=1}^{U}\sum_{v=1}^{V} \frac{\partial y^c}{\partial A_{u,v}^k}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_{k=1}^{K} \alpha_k^c \, A^k\right)
$$

Lesen wir die beiden Teilformeln Symbol für Symbol:
- **$A_{u,v}^k$** ist der Aktivierungswert in Zeile $u$, Spalte $v$ der $k$-ten Merkmalskarte der letzten Faltungsschicht (z. B. ein 7 × 7-Raster).
- **$\alpha_k^c$** ist das mittlere Gradienten-Gewicht von Karte $k$ für Zielklasse $c$ (positiv, wenn Karte $k$ für Klasse $c$ spricht; negativ, wenn sie gegen Klasse $c$ spricht).
- **$\text{ReLU}(\cdot) = \max(0, \cdot)$** behält am Ende ausschließlich Bildregionen mit **positivem Gesamteinfluß** auf Klasse $c$ übrig (Regionen, die eher für die Gegenklasse *„Uninfiziert“* sprechen, werden ausgeblendet).

:::slides-and-book{minutes="3.0" subtitle="Der Standard für erklärbare Faltungsnetze" title="Funktionsprinzip von Grad-CAM (Selvaraju et al., 2017)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/09-gradcam-prinzip.drawio.svg" alt="Vierstufiges Architekturdiagramm von Grad-CAM mit echten Hoch- und Tiefstellungen: 1. Eingabebild (Blutzelle 224x224x3) läuft vorwärts ins CNN; 2. Letzte Faltungsschicht liefert Merkmalskarten A^1 bis A^K (z. B. 7x7), die noch die räumliche Position bewahren; 3. Vorwärts zum Klassenscore y^c (Rohwert vor Softmax) und rückwärts per Ableitung dy^c/dA^k + Mittelwert über 7x7 zu je einem Wichtigkeitsgewicht alpha_k^c pro Karte; 4. Gewichtete Summe + ReLU -> L_Grad-CAM^c = ReLU(Summe_k alpha_k^c * A^k), hochskaliert von 7x7 auf 224x224 als farbige Aufmerksamkeits-Heatmap" />
<span class="ml-caption"><strong>Abbildung 7:</strong> Ablauf von <strong>Grad-CAM</strong> nach <strong>Selvaraju et al.</strong> [@selvaraju2017gradcam] (Verallgemeinerung von <strong>CAM</strong> [@zhou2016cam]): Die letzte Faltungsschicht verbindet Objektbedeutung mit räumlicher Ortsposition, ohne daß die Netzarchitektur verändert werden muß.</span>
</div>

> **Fazit zu Grad-CAM:** Funktioniert auf jedem Faltungsnetz (egal welche Klassifikationsschichten am Ende folgen) und zeigt als Wärmekarte (**Rot/Gelb = spricht stark für die Klasse**, **Blau = kaum Einfluß**), welche Bildregion die Vorhersage ausgelöst hat. Grenze: Die Detailschärfe ist durch das grobe Raster der letzten Faltungsschicht (z. B. 7 × 7) begrenzt.
<!-- notes -->
Ein wichtiges Detail in Box 3: Wir leiten immer den Rohwert y^c VOR der Softmax-Funktion ab! Nach Softmax würde bei 99,99 % Konfidenz die Steigung fast auf 0 abflachen, während der Rohwert y^c die volle Empfindlichkeit für jede Merkmalskarte behält.
:::

Wie setzt man diese Formel in **PyTorch** um? Um nicht in das fertige `torchvision`-Modell eingreifen zu müssen, registriert man auf der letzten Faltungsschicht (`last_conv_layer`, beim `MobileNetV2` also `model.features[-1]`) zwei kleine Beobachter-Funktionen (*Hooks*), die beim Vorwärtsdurchlauf die Merkmalskarten `feature_maps` und beim Rückwärtsdurchlauf deren Gradienten `gradients` mitschneiden. Ohne kryptische Einzeiler liest sich die komplette, kopierfertige Funktion klar Schritt für Schritt:

```python
import torch
import torch.nn.functional as F

def gradcam_pytorch(model, image_batch, last_conv_layer, target_class: int):
    model.eval()
    saved = {}

    # Zwei einfache Hilfsfunktionen speichern Karten A (vorwärts) und Gradienten G (rückwärts)
    def save_activations(_module, _inputs, output):
        saved["feature_maps"] = output

    def save_gradients(_module, _grad_in, grad_out):
        saved["gradients"] = grad_out[0]

    h_fwd = last_conv_layer.register_forward_hook(save_activations)
    h_bwd = last_conv_layer.register_full_backward_hook(save_gradients)

    # 1. Vorwärtsdurchlauf (requires_grad_ sichert Gradientenfluß auch bei eingefrorenem Backbone!)
    x_in = image_batch.detach().requires_grad_(True)
    model.zero_grad()
    logits = model(x_in)

    # 2. Rückwärtsdurchlauf für den Roh-Score y^c der gewünschten Zielklasse
    logits[0, target_class].backward()
    h_fwd.remove()  # Beobachter sofort wieder abmelden (verhindert Speicherlecks auf GPU/MPS)
    h_bwd.remove()

    # 3. Wichtigkeitsgewicht alpha je Karte = Mittelwert der Gradienten über Höhe & Breite (7x7)
    A = saved["feature_maps"][0]          # Form: [K Kanäle, 7, 7]
    G = saved["gradients"][0]             # Form: [K Kanäle, 7, 7]
    alpha = G.mean(dim=(1, 2))            # Form: [K Kanäle] -> 1 Gewicht je Karte

    # 4. Gewichtete Summe aller K Karten + ReLU + Normierung auf [0, 1]
    weighted_sum = torch.zeros_like(A[0]) # Startet mit leerer 7x7-Karte
    for k in range(A.shape[0]):
        weighted_sum = weighted_sum + alpha[k] * A[k]

    cam = F.relu(weighted_sum).detach()
    return cam / cam.max().clamp(min=1e-8)
```

Beachten Sie, wie durchsichtig die Schleife in Schritt 4 ist: Jede der $K$ Merkmalskarten `A[k]` wird mit ihrem skalaren Gewicht `alpha[k]` multipliziert und zur 7 × 7-Summenkarte addiert, bevor `F.relu` negative Beiträge abschneidet und die letzte Zeile die Werte auf das Intervall $[0, 1]$ skaliert (im Notebook läßt sich diese Schleife selbstverständlich auch kompakt als Vektorprodukt schreiben).

:::slides-only{minutes="2.5" subtitle="Die vier Rechenschritte übersichtlich in PyTorch"}
### Grad-CAM in PyTorch: Vier klare Schritte von der Karte zur Heatmap
<div class="ml-cols">
<div class="ml-stack">

```python
# 1. Vorwärts zum Roh-Score (Logit) der Zielklasse c
logits = model(x_in)

# 2. Rückwärts: Gradienten an letzter Conv-Schicht holen
model.zero_grad()
logits[0, target_class].backward()

# 3. Mittelwert über 7x7 Felder -> 1 Gewicht alpha[k]
alpha = gradients.mean(dim=(1, 2))

# 4. Gewichtete Summe aller Karten A[k] + ReLU
cam = sum(alpha[k] * feature_maps[k] for k in range(K))
cam = torch.relu(cam)
```

</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Was passiert in den vier Schritten?</strong>
<ol>
<li><strong>Vorwärtsdurchlauf:</strong> Speichert die 7 × 7-Merkmalskarten <code>feature_maps</code> der letzten Faltungsschicht.</li>
<li><strong>Rückwärtsdurchlauf:</strong> Berechnet per <code>.backward()</code>, wie empfindlich Klasse <em>c</em> auf jede Karte reagiert.</li>
<li><strong>Mittelwert:</strong> Verdichtet jede Gradienten-Karte zu einem Kanalgewicht <code>alpha[k]</code>.</li>
<li><strong>Überlagerung + ReLU:</strong> Addiert die gewichteten Karten und behält nur positive Treiber.</li>
</ol>
</div>
</div>
</div>

> **Universell einsetzbar:** Für `MobileNetV2` wählen Sie `model.features[-1]`, für `ResNet50` `model.layer4[-1]`; die vollständige Funktion inklusive PyTorch-Hooks steht kopierfertig im Buch & Notebook!
<!-- notes -->
So aufgeräumt versteht jede und jeder im Hörsaal sofort die Eins-zu-eins-Übersetzung zwischen unserer 4-Boxen-Grafik auf der vorherigen Folie und dem PyTorch-Code: Vorwärts -> Rückwärts -> Mittelwert -> ReLU-Summe!
:::

---

## Algorithmischer Bias, Fairness und Rechtsrahmen

*Stufe 2: Ursachen von Verzerrungen, Proxy-Variablen, Unmöglichkeitstheorem & EU AI Act*

:::slides-only{layout="section" minutes="0.5"}
# 3. Bias, Fairness & KI-Regulierung
## Wie Verzerrungen entstehen, warum Spaltenlöschen scheitern kann & der EU AI Act
:::

### Wie Verzerrungen in Modelle gelangen: Vier strukturelle Eintrittsstellen

Sobald ein XAI-Verfahren offenlegt, worauf sich ein Modell stützt, folgt unmittelbar der nächste Prüfschritt: **Sind diese gelernten Muster fachlich sachgerecht und fair?**

Im Alltagsgespräch verbindet man „Voreingenommenheit“ mit persönlicher Absicht. Im Machine Learning ist **algorithmischer Bias (*systematische Verzerrung*)** dagegen ein struktureller Mechanismus: Ein Optimierungsalgorithmus besitzt kein moralisches Urteil, sondern komprimiert die statistischen Muster seiner Trainingsdaten möglichst verlustarm in Modellgewichte (**unsere Kernthese**). Enthalten Datenerhebung, Meßgeräte oder die gewählte Zielgröße historische Schieflagen, reproduziert und skaliert das Modell genau diese Schieflagen bei tausenden Entscheidungen pro Sekunde [@suresh2021harm; @barocas2023fairml]. Entlang des ML-Prozesses (**Vorlesung 06**) unterscheiden **Harini Suresh und John Guttag (2021)** [@suresh2021harm] vor allem **vier Eintrittsstellen**:

1. **Meß- und Geräte-Bias (*Measurement & Hardware Bias*):** Unterschiedliche Standorte erfassen Daten mit verschiedenen Geräten, Beleuchtungen oder Laborprotokollen. Im Röntgen-Fall von **Zech et al. (2018)** [@zech2018pneumonia] koppelte das Modell die Schweregrad-Prognose an mobile Intensivstations-Scanner; in der Mikroskopie führen abweichende Färbeprotokolle kleiner Landpraxen gegenüber Universitätskliniken zu systematisch höheren Fehlerraten auf externen Einsendungen.
2. **Auswahl- und Ablehnungs-Bias (*Selection / Reject-Inference Bias*, Rückblick VL 02):** Ein historischer Kreditdatensatz kennt das wahre Rückzahlungsverhalten ausschließlich für Personen, **denen die Bank früher bereits einen Kredit gewährt hatte**! Wer vor zehn Jahren durch starre Hausregeln abgewiesen wurde (z. B. Berufsanfänger oder Freiberufler), konnte nie durch pünktliche Rückzahlung das Gegenteil beweisen und fehlt systematisch auf der positiven Seite des Trainingsdatensatzes.
3. **Zielvariablen-Bias (*Label / Proxy-Target Bias*):** Häufig läßt sich das eigentliche Fachziel (*„Wie hoch ist der tatsächliche medizinische Behandlungs- oder technische Wartungsbedarf?“*) nicht direkt als Zahl ablesen, und Teams trainieren statt dessen auf einer bequemen Ersatzgröße wie *„historische Ausgaben in Euro“*. Hatte eine ländliche Region in der Vergangenheit schlechteren Zugang zu Fachärzten oder Servicetechnikern, fielen dort geringere Kosten an, und das Modell stuft diese unterversorgte Region fälschlich als *„niedriger Bedarf“* ein [@suresh2021harm; @barocas2023fairml]!
4. **Rückkopplungsschleifen im Betrieb (*Feedback Loops*):** Sobald ein Modell produktiv eingesetzt wird, beeinflussen seine Vorhersagen die zukünftigen Trainingsdaten: Standorte oder Kundengruppen, die das Modell heute aussortiert, erzeugen morgen keine positiven Erfolgsdaten, wodurch sich eine anfängliche Schieflage von Modellgeneration zu Modellgeneration selbst verstärkt.

:::slides-only{minutes="2.5" subtitle="Vier strukturelle Eintrittsstellen nach Suresh & Guttag (2021)"}
### Wie Verzerrungen in Modelle gelangen: Vier strukturelle Eintrittsstellen
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Daten- &amp; Meß-Ebene [@suresh2021harm]</strong>
<ul>
<li><strong>Geräte- &amp; Standort-Bias:</strong> Abweichende Röntgenscanner (<code>PORTABLE</code> [@zech2018pneumonia]), Mikroskope oder Färbungen je Standort.</li>
<li><strong>Auswahl-Bias (<em>Reject Inference</em>):</strong> Banken kennen die wahre Rückzahlung nur von <strong>früher bewilligten</strong> Kunden, niemals von Abgelehnten (VL 02)!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Zielvariablen- &amp; Betriebs-Ebene [@barocas2023fairml]</strong>
<ul>
<li><strong>Verzerrte Zielgröße (<em>Label Bias</em>):</strong> Modell prognostiziert historische <em>Ausgaben</em> statt realen <em>Bedarf</em> (benachteiligt unterversorgte Gruppen).</li>
<li><strong>Feedback-Loop (<em>Selbstverstärkung</em>):</strong> Lehnt das Modell heute z. B. fast alle jungen Antragsteller ab, entstehen für diese Gruppe keine neuen Rückzahlungsdaten; das Folgemodell lernt fast nur noch aus bestätigten Altgruppen und verschärft die Ablehnung junger Kreditantragsteller weiter.</li>
</ul>
</div>
</div>
</div>

> **Kernerkenntnis:** Algorithmischer Bias entsteht fast nie durch „bösen Programmcode“, sondern dadurch, daß ein Optimierer **einseitige Stichproben oder unpassende Ersatz-Zielvariablen** konsequent komprimiert [@suresh2021harm].
<!-- notes -->
Alle vier Mechanismen treffen jedes Anwendungsfach gleichermaßen: BWL (Kredit-Reject-Inference), Medizin (Gerätepark & Ausgaben-Proxy) wie Ingenieurwesen (Wartungs-Feedback-Loops).
:::

### Warum das Löschen einer Spalte (*Fairness through Unawareness*) an Proxy-Variablen scheitern kann

Nehmen wir an, eine Bank stellt fest, daß ihr Modell junge Berufseinsteiger (Alter ≤ 25 Jahre) streng beurteilt, und möchte ausschließen, daß Antragsteller allein wegen ihres Alters benachteiligt werden. Der naheliegendste Gedanke vieler Teams lautet: *„Wir löschen die Spalte `age_years` einfach vor dem Training aus der Tabelle!“* In der Literatur heißt dieses Vorgehen **Fairness durch Nichtwissen (*Fairness through Unawareness*)** [@barocas2023fairml].

**Warum kann dieser einfache Schritt in der Praxis scheitern?** Ob das Weglassen einer Spalte ihre Wirkung tatsächlich beseitigt, hängt davon ab, wie stark die verbleibenden Spalten mit dem gelöschten Merkmal zusammenhängen:
- Wäre das gelöschte Merkmal statistisch völlig unabhängig von allen übrigen Spalten, würde das Löschen tatsächlich genügen.
- In realen Wirtschafts-, Sozial- und Gesundheitsdaten sind Merkmale jedoch eng miteinander verwoben! Selbst ohne die Spalte `age_years` enthält unser Kreditformular zahlreiche **Stellvertreter-Merkmale (*Proxy Variables*)**, die indirekt eng mit dem Lebensalter verknüpft sind: eine kurze Beschäftigungsdauer (< 1 Jahr), Wohnstatus Miete statt abbezahltem Wohneigentum, ein noch geringes Sparguthaben (< 100 DM), keine Unterhaltspflichtigen oder typische Erstanschaffungs-Zwecke.

Prüfen wir auf unserem **UCI German Credit Datensatz** [@hofmann1994germancredit] quantitativ, wie stark dieser Proxy-Effekt ausfällt:
1. Trainieren wir ein separates Prüfmodell **komplett ohne die Spalte `age_years`**, kann es allein aus den übrigen 17 sachlichen Antragsfeldern mit **ROC-AUC = 0,80** vorhersagen, ob ein Antragsteller höchstens 25 Jahre alt ist!
2. Streichen wir `age_years` aus unserem eigentlichen Kredit-Risikomodell, sinkt die Fehlablehnungsrate tatsächlich zuverlässig zahlender Berufseinsteiger (FPR) bei Schwelle $\tau = 0{,}50$ zwar von 37,0 % auf **22,2 %** (das Löschen nimmt also den *direkten* Altersaufschlag heraus), sie bleibt aber über die Proxy-Spalten immer noch **zweieinhalbmal so hoch** wie bei zuverlässigen etablierten Kunden (**8,8 %**)!
3. Noch problematischer wäre es, das Merkmal komplett aus dem gesamten Prüfbestand zu löschen: Ohne die Gruppenspalte im Audit-Testset kann das Unternehmen hinterher **nicht einmal mehr messen**, ob eine Gruppe doppelt oder dreimal so häufig fälschlich abgelehnt wird! *(Genau aus diesem Grund hat der europäische Gesetzgeber mit dem **Digital Omnibus on AI, VO (EU) 2026/1744**, den früheren engen Art. 10 Abs. 5 gestrichen und durch den neuen, breiteren **Art. 4a EU AI Act** ersetzt: Er erlaubt Anbietern wie Betreibern ausdrücklich die zweckgebundene Auswertung schützenswerter Merkmale zur Bias-Erkennung und -Korrektur unter strengen Sicherheits- und Löschauflagen [@eu2024aiact; @eu2026omnibus].)*

:::slides-only{minutes="2.5" subtitle="Warum korrelierte Begleitmerkmale gelöschte Spalten teilweise ersetzen"}
### Warum „Spalte löschen“ (*Fairness through Unawareness*) an Proxys scheitern kann
- **Die naheliegende Idee:** Um Berufseinsteiger (≤ 25 J.) nicht über das Lebensalter abzustrafen, entfernt das Team die Spalte `age_years` vor dem Training.
- **Wann das scheitern kann (Proxy-Variablen [@barocas2023fairml]):** Korrelieren übrige Spalten stark **mit dem Alter**, rekonstruieren Ensembles und Netze die Gruppenzugehörigkeit indirekt über Stellvertreter wie Beschäftigungsdauer < 1 Jahr, Wohnstatus Miete, Sparguthaben < 100 DM oder fehlendes Wohneigentum.
- **Messung auf UCI German Credit [@hofmann1994germancredit]:** Die übrigen 17 Spalten verraten Alter ≤ 25 mit **ROC-AUC = 0,80**; die Fehlablehnung zuverlässiger junger Zahler sinkt zwar von 37,0 % auf **22,2 %**, bleibt aber **2,5× höher** als bei Etablierten (**8,8 %**)!

> **Wichtige Audit-Regel (gestützt durch Art. 4a EU AI Act [@eu2026omnibus]):** Sensible Merkmale gehören nicht unreflektiert als Trainings-Input ins Modell, müssen für die **unabhängige Fairness-Prüfung auf dem Testset** aber zweckgebunden meßbar bleiben!
<!-- notes -->
Beachten Sie die Nuance: Das Weglassen der Spalte Alter reduziert die Lücke durchaus (von 37,0 % auf 22,2 %), beseitigt sie wegen der korrelierten Proxy-Merkmale aber keineswegs! Wer die Spalte ohne anschließendes Gruppen-Audit löscht, wiegt sich in falscher Sicherheit.
:::

### Was bedeutet „fair“? Drei Kriterien und das Unmöglichkeitstheorem

Um ein Entscheidungssystem sauber auf Gruppen-Fairness zu prüfen, werten wir die **Konfusionsmatrix aus Vorlesung 06** getrennt für Gruppe $A$ (z. B. Berufseinsteiger ≤ 25 J.) und Gruppe $B$ (Etablierte > 25 J.) aus. Dabei sei $Y = 1$ ein tatsächlicher Zahlungsausfall ($Y = 0$: pünktliche Rückzahlung) und $\hat{Y} = 1$ die Modellwarnung *„hohes Risiko $\rightarrow$ Antrag abgelehnt“* ($\hat{Y} = 0$: *„Kredit bewilligt“*). In Wissenschaft, Wirtschaft und Recht stehen vor allem **drei Fairness-Forderungen** im Mittelpunkt [@chouldechova2017fair; @kleinberg2017tradeoffs; @barocas2023fairml]:

| Fairness-Kriterium | Verständliche Forderung am Kreditbeispiel | Mathematische Bedingung (Konfusionsmatrix VL 06) | Welche Perspektive steht dahinter? |
|---|---|---|---|
| **1. Demographische Parität** (*Demographic / Statistical Parity*) | *„Beide Gruppen sollen prozentual gleich oft eine Kreditzusage erhalten!“* | Gleiche Bewilligungsquote: $P(\hat{Y}=0 \mid A) = P(\hat{Y}=0 \mid B)$ | Teilhabe- & Quotenperspektive (unabhängig von historischer Ausfallrate) |
| **2. Fehlerratengleichheit** (*Equal Opportunity* / *Equalized Odds*) | *„Wer seinen Kredit **tatsächlich zuverlässig zurückzahlt** ($Y=0$), darf in Gruppe $A$ nicht häufiger fälschlich abgelehnt werden als in Gruppe $B$!“* | Gleiche Fehlablehnungsrate $\text{FPR}_A = \text{FPR}_B$ (*Equalized Odds* fordert zusätzlich gleiche Ausfall-Erkennung $\text{TPR}_A = \text{TPR}_B$) | **Chancengleichheit für zuverlässige Einzelpersonen** gleicher Bonität |
| **3. Kalibrierung / Predictive Parity** (*Maßstabsgleichheit*) | *„Unter allen vom Modell Abgelehnten ($\hat{Y}=1$) muß der Anteil tatsächlicher Ausfälle in beiden Gruppen gleich hoch sein!“* | Gleicher positiver Vorhersagewert $\text{PPV}_A = \text{PPV}_B$, also $P(Y=1 \mid \hat{Y}=1, A) = P(Y=1 \mid \hat{Y}=1, B)$ | **Einheitlicher Risikomaßstab** für Bank oder Versicherung |

:::slides-only{minutes="3.0" subtitle="Drei einleuchtende Forderungen auf Basis der Konfusionsmatrix (VL 06)"}
### Was heißt „fair“? Drei mathematische Gruppen-Kriterien [@barocas2023fairml]

| Kriterium | Verständliche Forderung am Kreditbeispiel | Kennzahl (VL 06) |
|---|---|---|
| **1. Demographic Parity** (*Bewilligungsgleichheit*) | Berufseinsteiger und Etablierte erhalten **prozentual gleich oft** eine Kreditzusage | Gleiche Bewilligungsquote $P(\hat{Y}=0)$ |
| **2. Equal Opportunity / Equalized Odds** (*Fehlerratengleichheit*) | Zuverlässige Zahler ($Y=0$) werden in beiden Gruppen **gleich selten fälschlich abgelehnt** | Gleiche Fehlablehnung $\text{FPR}$ (&amp; gleiche $\text{TPR}$) |
| **3. Predictive Parity / Kalibrierung** (*Maßstabsgleichheit*) | Unter den Abgelehnten ($\hat{Y}=1$) ist der **Anteil echter Ausfälle** in beiden Gruppen gleich hoch | Gleicher Risikotrefferwert $\text{PPV}$ |

> Jede dieser drei Forderungen klingt für sich genommen gerecht: **(1)** gleiche Bewilligungsquote, **(2)** gleiche Chance für zuverlässige Zahler, **(3)** gleicher Risikomaßstab je Ablehnung.
<!-- notes -->
Lassen Sie im Hörsaal kurz per Handzeichen abstimmen, welches Kriterium am überzeugendsten klingt, und stellen Sie dann die entscheidende Frage: „Warum programmieren wir unser Modell nicht einfach so, daß es ALLE DREI Kriterien gleichzeitig erfüllt?“
:::

Warum verlangen wir von einem guten Modell nicht einfach, **alle drei** Bedingungen gleichzeitig zu erfüllen? Im Jahr **2017** bewiesen **Alexandra Chouldechova** [@chouldechova2017fair] und unabhängig davon **Jon Kleinberg, Sendhil Mullainathan und Manish Raghavan** [@kleinberg2017tradeoffs] einen fundamentalen Satz: **das Unmöglichkeitstheorem der Gruppen-Fairness (*Fairness Impossibility Theorem*)**.

> **Satz (Unvereinbarkeit bei ungleichen Basisraten [@chouldechova2017fair; @kleinberg2017tradeoffs]):** Unterscheiden sich zwei Gruppen in ihrer realen **Grundhäufigkeit (*Basisrate*)** des Zielereignisses ($\pi_A = P(Y=1 \mid A) \neq \pi_B = P(Y=1 \mid B)$, in unserem Kreditdatensatz: **42,1 %** reale Ausfallquote bei Berufseinsteigern ≤ 25 J. gegenüber **27,2 %** bei Etablierten > 25 J.) und arbeitet das Modell nicht zu 100 % fehlerfrei, dann kann **kein Algorithmus der Welt** gleichzeitig **1. Bewilligungsgleichheit (Demographic Parity)**, **2. Fehlerratengleichheit (Equalized Odds)** und **3. Maßstabsgleichheit (Predictive Parity / Kalibrierung)** erfüllen!

Machen wir uns den Grund an einem einfachen Gedankenexperiment ohne jede Formel klar:
- Angenommen, der Risiko-Score unseres Modells ist für beide Gruppen sauber **kalibriert** (Kriterium 3 erfüllt: unter den Abgelehnten beider Gruppen sind z. B. jeweils 65 % echte Zahlungsausfälle).
- Weil in der jungen Gruppe real anteilig mehr Zahlungsausfälle vorkommen (42,1 % statt 27,2 %), muß ein kalibriertes Modell in dieser Gruppe insgesamt häufiger vor hohem Risiko warnen (damit ist Kriterium 1, gleiche Bewilligungsquote, bereits verletzt!).
- Da kein Modell perfekt zwischen guten und schlechten Zahlern trennen kann, geraten durch diese häufigeren Warnungen in der Gruppe mit höherer Basisrate zwangsläufig auch **prozentual mehr zuverlässige Zahler fälschlich über die Ablehnungsschwelle** ($\text{FPR}_{\text{Jung}} > \text{FPR}_{\text{Etabliert}}$, Kriterium 2 ist ebenfalls verletzt!).
- Heben wir umgekehrt die Ablehnungsschwelle $\tau_{\text{Jung}}$ für junge Antragsteller an (z. B. Ablehnung erst ab $\tau_{\text{Jung}} = 0{,}65$ statt ab $\tau = 0{,}50$), bis gute junge Zahler genauso selten fälschlich abgelehnt werden wie Etablierte (Kriterium 2 erfüllt), besteht die kleinere Gruppe der abgelehnten jungen Antragsteller fast nur noch aus Höchstrisikofällen: Dadurch verschiebt sich der positive Vorhersagewert (PPV) deutlich, und die einheitliche Kalibrierung (Kriterium 3) bricht auseinander! *Fachexperten, Ethik und Recht müssen deshalb vorab festlegen und dokumentieren, welches der drei Fairness-Ziele im jeweiligen Anwendungsfall Vorrang hat.*

:::slides-only{minutes="3.0" subtitle="Warum Fairness keine rein technische Optimierungsaufgabe ist"}
### Das Unmöglichkeitstheorem der Fairness (Chouldechova 2017; Kleinberg et al. 2017)
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Der mathematische Satz [@chouldechova2017fair; @kleinberg2017tradeoffs]</strong>
<ul>
<li><strong>Voraussetzung:</strong> Zwei Gruppen haben unterschiedliche reale Ausfallquoten (German Credit gesamt: <strong>42,1 % vs. 27,2 %</strong>) und kein Modell ist zu 100 % fehlerfrei.</li>
<li><strong>Beweisbares Ergebnis:</strong> Kein Modell kann gleichzeitig <strong>1. gleiche Bewilligungsquote</strong>, <strong>2. gleiche Fehlablehnung guter Zahler (FPR)</strong> und <strong>3. gleichen Risikomaßstab (PPV)</strong> erreichen!</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Bedeutung für die Praxis [@barocas2023fairml]</strong>
<ul>
<li><strong>Kein „Fairness-Schalter“ in Python:</strong> Wer eine Lücke per Schwellenwert τ auf 0 % senkt, vergrößert zwangsläufig eine der anderen Lücken.</li>
<li><strong>Bewußte Zielwahl nötig:</strong> <strong>Fachexperten</strong>, Ethik und Recht müssen <strong>vorab festlegen und dokumentieren</strong>, welches Fairness-Ziel im Einsatzfall Vorrang hat.</li>
</ul>
</div>
</div>
</div>

> **Konsequenz für die Praxis:** Sobald zwei Gruppen unterschiedlich oft vom Risikoereignis betroffen sind (42,1 % vs. 27,2 %), kann kein Algorithmus alle drei Fairness-Ziele zugleich erfüllen. Menschen müssen begründet entscheiden, ob gleiche Bewilligungsquote, gleiche Chance für zuverlässige Zahler oder ein einheitlicher Risikomaßstab Vorrang hat.
<!-- notes -->
Diese Erkenntnis ist für Wirtschaft, Verwaltung und Recht enorm wichtig: Man kann einem Entwicklungsteam nicht pauschal vorschreiben „Macht das Modell in jeder Hinsicht fair!“, sondern muß als Organisation transparent festlegen, welches der konkurrierenden Kriterien priorisiert wird.
:::

:::vertiefung{title="Mathematische & technische Vertiefung 2: Der dreizeilige algebraische Beweis des Unmöglichkeitstheorems (Chouldechova 2017)"}
Warum schließen unterschiedliche Basisraten $\pi = P(Y = 1)$ gleiche Kalibrierung ($\text{PPV}$) und gleiche Fehlerraten ($\text{FPR}, \text{TPR}$) exakt aus? Schreiben wir die Raten der Konfusionsmatrix aus **Vorlesung 06** für eine Gruppe mit Ausfall-Anteil $\pi$ und Rückzahler-Anteil $(1 - \pi)$ auf:
- Unter den $\pi$ echten Ausfällen erkennt das Modell den Anteil $\text{TPR}$, insgesamt also $\pi \cdot \text{TPR}$ Richtig-Positive.
- Unter den $(1 - \pi)$ zuverlässigen Zahlern lehnt das Modell den Anteil $\text{FPR}$ fälschlich ab, insgesamt also $(1 - \pi) \cdot \text{FPR}$ Falsch-Positive.
- Der **positive Vorhersagewert (*Predictive Parity*)** ist der Anteil echter Ausfälle an allen Abgelehnten:

$$\text{PPV} = \frac{\pi \cdot \text{TPR}}{\pi \cdot \text{TPR} + (1 - \pi) \cdot \text{FPR}}$$

Lösen wir diese Bruchgleichung nach der **Fehlablehnungsrate $\text{FPR}$** auf (**Chouldechova, 2017, Gleichung 2.6** [@chouldechova2017fair]), entsteht die exakte Identität:

$$\text{FPR} = \frac{\pi}{1 - \pi} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot \text{TPR}$$

Lesen Sie diese Gleichung Faktor für Faktor:
- Verlangen wir **gleiche Kalibrierung** ($\text{PPV}_A = \text{PPV}_B$, mit $0 < \text{PPV} < 1$) und **gleiche Ausfall-Erkennungsrate** ($\text{TPR}_A = \text{TPR}_B > 0$), dann sind die beiden hinteren Faktoren für Gruppe $A$ und Gruppe $B$ **exakt gleich**!
- Unterscheiden sich die beiden Gruppen jedoch in ihrer realen Basisrate ($\pi_A \neq \pi_B$, in unserem Datensatz $\frac{0{,}421}{0{,}579} = 0{,}727$ für Berufseinsteiger gegenüber $\frac{0{,}272}{0{,}728} = 0{,}374$ für Etablierte), ist der vordere Faktor $\frac{\pi}{1-\pi}$ in der jungen Gruppe fast **doppelt so groß**! Damit **muß** auch $\text{FPR}_A$ fast doppelt so hoch sein wie $\text{FPR}_B$: $\text{FPR}_A = \text{FPR}_B$ ist mathematisch ausgeschlossen (vgl. auch **Anhang B**).
:::

---

### Rechtlicher Rahmen in Europa: EU AI Act & DSGVO Artikel 22

In der Europäischen Union sind Erklärbarkeit, Bias-Kontrolle und menschliche Aufsicht verbindliches Recht. Für die Praxis greifen zwei Verordnungen unmittelbar ineinander:

#### 1. Die EU-KI-Verordnung (*EU AI Act*, VO (EU) 2024/1689 [@eu2024aiact] + *Digital Omnibus*, VO (EU) 2026/1744 [@eu2026omnibus])

Der am 12. Juli 2024 veröffentlichte und seit 1. August 2024 in Kraft getretene **EU AI Act** reguliert **nicht eine bestimmte mathematische Formel** (ein Entscheidungsbaum und ein tiefes Netz werden rechtlich nach demselben Maßstab gemessen!), sondern stuft Systeme nach ihrem **konkreten Verwendungszweck und Schadensrisiko für Grundrechte, Gesundheit und Sicherheit** in vier Risikoklassen ein (Abbildung 8):

- **Stufe 1: Unannehmbares Risiko, gesetzlich verboten (Art. 5, verbindlich seit 2. Februar 2025 bzw. Erweiterung seit 2. Dezember 2026):** Welche KI-Praktiken sind in der EU konkret untersagt? Artikel 5 verbietet ausdrücklich:
  1. *Unterschwellige, manipulative oder täuschende Techniken*, die Entscheidungen einer Person wesentlich verzerren und zu erheblichem Schaden führen,
  2. *Gezieltes Ausnutzen von Schwächen schutzbedürftiger Gruppen* aufgrund von Alter, Behinderung oder einer extremen sozialen bzw. wirtschaftlichen Notlage,
  3. *Allgemeines Social Scoring* (Bewertung von Menschen anhand ihres Sozialverhaltens oder vermuteter Persönlichkeitsmerkmale mit nachteiligen Folgen in sachfremden Lebensbereichen),
  4. *Kriminalitäts-Risikoprognosen für Einzelpersonen*, die sich ausschließlich auf Profiling oder Persönlichkeitsmerkmale statt auf objektive Tatbeiträge stützen,
  5. *Ungezieltes massenhaftes Abgreifen (Scraping) von Gesichtsbildern* aus dem Internet oder aus Überwachungskameras zum Aufbau von Gesichtserkennungsdatenbanken,
  6. *Emotionserkennung am Arbeitsplatz und in Bildungseinrichtungen* (also auch in Schulen und Hochschulen, außer zu rein medizinischen oder sicherheitstechnischen Zwecken!),
  7. *Biometrische Kategorisierung* zur Ableitung sensibler Merkmale (wie politischer Meinung, Religion oder sexueller Orientierung) sowie *biometrische Echtzeit-Fernidentifikation im öffentlichen Raum* zu Strafverfolgungszwecken (außerhalb eng begrenzter richterlicher Ausnahmen bei schwersten Straftaten oder akuter Lebensgefahr),
  8. *Erzeugung oder Manipulation nicht-einvernehmlicher intimer Bildaufnahmen* (*Deepfake-Mißbrauch*) sowie *Darstellungen sexuellen Kindesmißbrauchs (CSAM)* (durch VO (EU) 2026/1744 ergänzt, verbindlich seit 2. Dezember 2026 [@eu2026omnibus]).
  *(Parallel verpflichtet **Art. 4** in der durch VO (EU) 2026/1744 präzisierten Fassung Anbieter und Betreiber, rollen- und kontextbezogene Maßnahmen zur Förderung der **KI-Kompetenz / AI Literacy** ihrer Mitarbeitenden zu ergreifen, ohne starre formale Zertifikatspflicht [@eu2024aiact; @eu2026omnibus].)*
- **Stufe 2: Hohes Risiko, zulässig nur unter strengen Auflagen (Art. 6, Anhang I & Anhang III):** Hierunter fallen zum einen sicherheitsrelevante KI-Komponenten regulierter Produkte (**Anhang I**, z. B. **Medizinprodukte und In-vitro-Diagnostika** wie ein klinisches Malaria-Screening, Aufzüge, Luftfahrt, Fahrzeuge), zum anderen eigenständige KI-Systeme in acht grundrechtssensiblen Bereichen (**Anhang III**): darunter **Bewerberauswahl, Beförderung und Arbeitszuteilung (HR)**, **Zulassung und Prüfungsbewertung in Schule und Hochschule**, **Kreditwürdigkeitsprüfung und Bonitäts-Scoring natürlicher Personen (Anhang III Nr. 5b!)**, Risikobewertung in der Kranken- und Lebensversicherung, kritische Infrastruktur sowie Justiz und Migration. *Aktueller Fristenstand:* Während die Pflichten für **Allzweck-KI-Modelle (*General-Purpose AI / GPAI*, Kapitel V)** am 2. August 2025 starteten, hat der europäische Gesetzgeber mit dem **Digital Omnibus on AI (Verordnung (EU) 2026/1744 vom Juli 2026)** [@eu2026omnibus] den verbindlichen Anwendungsstichtag für Hochrisiko-Systeme nach **Anhang III auf den 2. Dezember 2027** (und für Produkt-KI nach **Anhang I auf den 2. August 2028**) gelegt, damit die harmonisierten europäischen Prüfnormen rechtzeitig vorliegen.
- **Stufe 3: Spezifisches Transparenzrisiko mit Kennzeichnungspflichten (Art. 50, voll anwendbar seit 2. August bzw. 2. Dezember 2026):** Systeme, die direkt mit Menschen kommunizieren (z. B. Kundenservice-Chatbots), müssen klar offenlegen, daß das Gegenüber eine KI ist; künstlich erzeugte oder manipulierte Audio-, Bild- und Videoinhalte (*Deepfakes*) müssen maschinenlesbar als synthetisch gekennzeichnet werden (auch die Übergangsfrist für ältere Bestandssysteme nach Art. 50 Abs. 2 / Art. 111 Abs. 4 lief am 2. Dezember 2026 ab; mehr dazu in **Vorlesung 11**).
- **Stufe 4: Minimales Risiko, frei von zusätzlichen AI-Act-Zulassungspflichten:** Die große Mehrheit klassischer Unternehmens- und Industrieanwendungen (Spam-Filter, Produktempfehlungen, Lagerbestands- und Absatzprognosen, vorausschauende Maschinenwartung ohne Personengefährdung) fällt in diese freie Basisstufe.

:::slides-and-book{minutes="3.0" subtitle="Vier Risikoklassen nach Einsatzzweck & aktueller Fristenstand 2025 bis 2028" title="Der EU AI Act im Überblick: Risikopyramide & Rechtsstand (VO 2024/1689 + 2026/1744)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/diagrams/09-eu-ai-act-risikopyramide.drawio.svg" alt="Vierstufige Risikopyramide des EU AI Act (VO (EU) 2024/1689 + Digital Omnibus VO (EU) 2026/1744): Spitze 1. Unannehmbares Risiko VERBOTEN (Art. 5, seit 2. Feb. 2025, inkl. Social Scoring, Manipulation, Emotionserkennung am Arbeitsplatz & in Hochschulen, Gesichts-Scraping, plus KI-Kompetenzpflicht Art. 4); Stufe 2. Hohes Risiko STRENGE AUFLAGEN (Art. 6, Anhang I & III: Kredit-Scoring, HR, Bildung, Medizinprodukte; Pflichten zu Daten-Governance, Doku, Logging, Transparenz & Human-in-the-Loop Art. 14; Frist nach VO 2026/1744: Anhang III ab 2. Dez. 2027, Anhang I ab 2. Aug. 2028); Stufe 3. Transparenzrisiko KENNZEICHNUNGSPFLICHT (Art. 50, seit 2. Aug. 2026, GPAI seit 2. Aug. 2025: Chatbots & Deepfake-Markierung); Basis 4. Minimales Risiko FREI EINSETZBAR (Spam-Filter, Lagerprognose, Empfehlungen; allgemeines Recht wie DSGVO Art. 22 gilt weiter)" />
<span class="ml-caption"><strong>Abbildung 8:</strong> Die vier Risikostufen der <strong>EU-KI-Verordnung</strong> [@eu2024aiact] samt den aktualisierten Anwendungsfristen durch den <strong>Digital Omnibus on AI</strong> [@eu2026omnibus]. Maßgeblich ist stets der <strong>konkrete Einsatzzweck</strong>, nicht der mathematische Modelltyp.</span>
</div>

> **Einordnung unserer beiden Use Cases:** Sowohl ein klinisches **Malaria-Diagnosesystem** (Medizinprodukt, Anhang I) als auch ein **Kreditwürdigkeits-Scoring** (Anhang III Nr. 5b) gehören im Praxiseinsatz in **Stufe 2 (Hochrisiko-KI)**!
<!-- notes -->
Wichtiger Praxiswert für das WS 26/27: Ältere Übersichten aus dem Jahr 2024 nennen für Hochrisiko-KI noch pauschal August 2026. Mit der Änderungsverordnung (EU) 2026/1744 (Digital Omnibus on AI) kennen Ihre Studierenden den tatsächlichen aktuellen Rechtsstand: Verbote (Art. 5), AI Literacy (Art. 4), GPAI und Transparenz (Art. 50) gelten bereits; Anhang-III-Hochrisikosysteme müssen bis zum 2. Dezember 2027 vollständig konform sein.
:::

#### 2. Was folgt technisch aus den Hochrisiko-Pflichten (Art. 9 bis 15 AI Act) und aus Artikel 22 DSGVO?

Für Entwickler und Fachabteilungen übersetzen sich die Gesetzestexte direkt in die Werkzeuge dieses Kapitels:
- **Risikomanagement, Daten-Governance & Bias-Prüfdaten (Art. 9, Art. 10 & neuer Art. 4a EU AI Act):** Trainings-, Validierungs- und Testdaten müssen für die Zielpopulation repräsentativ sein und dokumentiert auf **systematische Verzerrungen (Biases) und Untergruppen-Fehler** geprüft werden. Damit diese Prüfung nicht am Datenschutz scheitert, schafft der durch VO (EU) 2026/1744 neu eingefügte **Art. 4a EU AI Act** (an Stelle des gestrichenen früheren Art. 10 Abs. 5) für Anbieter und Betreiber eine ausdrückliche Rechtsgrundlage, besondere Kategorien personenbezogener Daten zweckgebunden zur Bias-Erkennung und -Korrektur auszuwerten, sofern strikte Schutz-, Zugriffs- und Löschpflichten eingehalten werden [@eu2026omnibus].
- **Technische Dokumentation, Logging & Gebrauchs-Transparenz (Art. 11 bis 13 EU AI Act):** Betreiber müssen nachvollziehen können, welche Eingangsmerkmale genutzt werden, wie hoch Genauigkeit und Fehlerraten **getrennt nach relevanten Untergruppen** ausfallen und in welchen Situationen dem System nicht vertraut werden darf.
- **Wirksame menschliche Aufsicht (*Human Oversight*, Art. 14 EU AI Act):** Hochrisiko-Systeme müssen so gestaltet sein, daß geschulte Personen Vorschläge verstehen, hinterfragen und jederzeit überstimmen können. Das Gesetz warnt dabei ausdrücklich vor dem **Automatisierungs-Bias (*Automation Bias*)**, also der psychologischen Tendenz, maschinelle Empfehlungen unter Zeitdruck unkritisch durchzuwinken: Ohne verständliche XAI-Anzeige (wie `Grad-CAM` im Mikroskopbild oder einen `TreeSHAP`-Waterfall am Kreditantrag) bleibt menschliche Aufsicht eine bloße Formalie!
- **Artikel 22 DSGVO & EuGH-SCHUFA-Urteil (gelten bereits heute unmittelbar für jedes Personen-Scoring!) [@eu2016gdpr; @eugh2023schufa]:** Unabhängig von den Übergangsfristen des EU AI Act schützt Art. 22 DSGVO seit 2018 jede Person davor, einer **ausschließlich automatisierten Einzelentscheidung (einschließlich Profiling)** mit rechtlicher oder ähnlich erheblicher Wirkung unterworfen zu werden (etwa einer vollautomatischen Kreditablehnung, einem maßgeblichen Auskunftei-Score gemäß **EuGH-Urteil C-634/21 (SCHUFA, 2023)** [@eugh2023schufa] oder dem unkontrollierten Werbe-Profiling im Xandr-Fall aus **Vorlesung 03** [@keegan2023xandr]). Wo das Gesetz eine automatisierte Vorprüfung ausnahmsweise zuläßt, muß der Betreiber zwingend **drei Betroffenenrechte** gewährleisten (ergänzt durch das Auskunftsrecht aus **Art. 15 Abs. 1 lit. h DSGVO**): **(1)** aussagekräftige Informationen über die involvierte Entscheidungslogik, **(2)** das Recht auf Darlegung des eigenen Standpunkts und **(3)** das Recht auf Anfechtung und echte Neuprüfung durch einen Menschen [@eu2016gdpr; @wachter2017counterfactual].

:::slides-only{minutes="2.5" subtitle="Was Entwickler und Fachabteilungen konkret umsetzen müssen"}
### Hochrisiko-Pflichten (Art. 9–15 AI Act) & DSGVO Artikel 22
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>5 Kernpflichten für Hochrisiko-KI [@eu2024aiact]</strong>
<ol>
<li><strong>Risikomanagement (Art. 9):</strong> Laufende Risikoprüfung über den gesamten Lebenszyklus.</li>
<li><strong>Daten-Governance (Art. 10 &amp; 4a):</strong> Repräsentative Splits &amp; dokumentierte <strong>Bias-Prüfung</strong> [@eu2026omnibus].</li>
<li><strong>Doku &amp; Logging (Art. 11/12):</strong> Lückenlose Protokollierung aller Daten- &amp; Modellversionen.</li>
<li><strong>Transparenz (Art. 13):</strong> Offenlegung von Untergruppen-Fehlerraten &amp; Systemgrenzen.</li>
<li><strong>Menschliche Aufsicht (Art. 14):</strong> <em>Human-in-the-Loop</em> + Schutz vor blindem Abnicken (<em>Automation Bias</em>).</li>
</ol>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>DSGVO Art. 22 (gilt schon heute für jedes Scoring!) [@eu2016gdpr]</strong>
<ul>
<li><strong>Grundsatz:</strong> Keine rein vollautomatischen Entscheidungen mit erheblicher Rechts- oder Lebenswirkung (z. B. Kreditablehnung, Bewerbungs-Aussortierung, Profiling [@keegan2023xandr; @eugh2023schufa]).</li>
<li><strong>Wenn zulässig, dann 3 Pflichtrechte für Betroffene:</strong><br/>1. <strong>Aussagekräftige Info über die Entscheidungslogik</strong> (SHAP / Kontrafaktum [@wachter2017counterfactual]),<br/>2. <strong>Eigene Stellungnahme</strong>,<br/>3. <strong>Echte Überprüfung durch einen Menschen</strong>!</li>
</ul>
</div>
</div>
</div>

> **Merksatz für die Praxis:** XAI-Werkzeuge (`Grad-CAM`, `TreeSHAP`, Kontrafakten) und Untergruppen-Audits sind kein theoretisches Beiwerk, sondern das konkrete **technische Werkzeug**, um **Art. 10 bis 14 EU AI Act** und **Art. 22 DSGVO** zu erfüllen!
<!-- notes -->
Wichtiger Hinweis zu Art. 14 EU AI Act („Automation Bias“): Es genügt rechtlich NICHT, wenn ein Sachbearbeiter pro Stunde 300 KI-Ablehnungen ohne Begründung im Sekundentakt per Enter-Taste bestätigt. Echte menschliche Aufsicht setzt voraus, daß die Software dem Menschen die Entscheidungsgründe verständlich vorlegt!
:::

---

## Case Study: Zwei Praxis-Fallstudien (Use Cases) aus Medizin und Kreditvergabe

*Stufe 2: Vollständige Anwendung mit Diagnose, Live-Laboren, Trade-offs & rechtskonformer Lösung*

:::slides-only{layout="section" minutes="0.5"}
# 4. Zwei Praxis-Fallstudien (Use Cases)
## Use Case 1: Feature Maps, Grad-CAM & ViT-Attention · Use Case 2: German Credit SHAP- & Fairness-Audit
:::

Führen wir alle Werkzeuge dieses Kapitels nun in **zwei komplementären Praxis-Fallstudien (*Use Cases*)** zusammen: zuerst auf unseren **Computer-Vision-Modellen aus Vorlesung 08** (`MobileNetV2`, `CompactMalariaCNN` und `ViT-Tiny` auf NIH Malaria [@rajaraman2018malaria]), anschließend auf einem **Hochrisiko-Kreditscoring** nach EU AI Act Anhang III Nr. 5b (`UCI Statlog German Credit` [@hofmann1994germancredit]).

### Use Case 1 (Computer Vision): Blickt unser `MobileNetV2` auf den Malaria-Parasiten oder auf den Zellrand?

Lösen wir die offene Vertrauensfrage aus **[Vorlesung 08](/08-computer-vision-cnn/)** auf! Dort hatten wir ein auf ImageNet vortrainiertes `MobileNetV2` [@sandler2018mobilenetv2] in zwei Stufen auf den NIH-Blutzellen trainiert (neben `EfficientNet-B0`, unserem eigenen `CompactMalariaCNN` und `ViT-Tiny`):
- **Befund in Phase 1 (*Feature Extraction*, Backbone eingefroren):** Alle Faltungsfilter aus ImageNet blieben unverändert (`requires_grad = False`), lediglich der neue lineare Klassifikationskopf wurde bei 224 × 224 Auflösung angepaßt. Auf dem kompakten Grad-CAM-Auswerteset (300 Testzellen aus `nih_malaria_patients_mini.npz`; im vollen Patienten-Testsplit aus **Vorlesung 08** mit 3.585 Zellen erreichte Phase 2 96,5 %) erzielt bereits dieses schnelle Modell **90,3 % Genauigkeit** und stuft die infizierte Blutzelle in Abbildung 9 (Panel 1, mit deutlichem violettem *Plasmodium*-Erreger rechts im Zellplasma) mit **84,6 % Wahrscheinlichkeit** als „Infiziert“ ein.
- **Der Befund unter `Grad-CAM` (Panel 2):** Wenden wir unsere PyTorch-Funktion `gradcam_pytorch` auf die letzte Faltungsschicht `model.features[-1]` (7 × 7-Raster) des Phase-1-Modells an, zieht sich der Aufmerksamkeits-Hotspot breit entlang der äußeren rechten **Zellkontur** (76,2 % mittlere Aktivierung auf dem Erreger). Die Erklärung leuchtet ein: Die eingefrorenen ImageNet-Filter wurden auf Alltagsfotos (Hunde, Fahrzeuge, Tassen) optimiert, bei denen vor allem die äußere Objektkontur zählt!
- **Die Schärfung durch Phase-2-Fine-Tuning (Panel 3 & 4):** Sobald wir die oberen Merkmalsblöcke (`features[12:]`) mit kleiner Lernrate ($\eta = 1{,}5 \cdot 10^{-4}$) für die Mikroskopiedomäne auftauen, verschiebt sich die interne Repräsentation spürbar. Auf dem Mini-Testset steigt die Genauigkeit um +5,3 Prozentpunkte (**90,3 % → 95,7 %**), und der **`Grad-CAM`-Fokus direkt auf dem violetten Krankheitserreger klettert von 76,2 % auf 96,1 %**! Erst das visuelle Audit macht diesen qualitativen Unterschied zwischen breiter Rand-Orientierung und gezielter Erreger-Lokalisierung sichtbar.

:::slides-and-book{minutes="3.0" subtitle="Use Case 1 (Vision): Auflösung unserer Vertrauensfrage aus Vorlesung 08" title="Use Case 1: PyTorch Grad-CAM prüft MobileNetV2 (Phase 1 vs. Phase 2)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/09-malaria-gradcam-vergleich.png" alt="Vierteiliger PyTorch-Grad-CAM-Befund auf einer echten infizierten NIH-Testzelle (224x224): 1. Originalzelle mit violettem Parasit rechts sichtbar; 2. Phase 1 Backbone eingefroren (Vorhersage 84,6 % Infiziert, breiter Rand-Fokus 76,2 %); 3. Phase 2 Obere Blöcke aufgetaut (Vorhersage 69,0 % Infiziert, präziser Parasiten-Fokus 96,1 %); 4. Balkenvergleich zeigt Anstieg der Mini-Test-Genauigkeit von 90,3 % auf 95,7 % (+5,3 %-Pkt.) und Sprung des Grad-CAM-Fokus auf den Parasiten von 76,2 % auf 96,1 %" />
<span class="ml-caption"><strong>Abbildung 9:</strong> Visuelles Audit unseres <code>MobileNetV2</code> aus <strong>Vorlesung 08</strong> mit <strong>PyTorch-Grad-CAM</strong> [@selvaraju2017gradcam; @sandler2018mobilenetv2] bei 224×224 Auflösung (7×7-Raster): Erst <strong>Phase-2-Fine-Tuning</strong> (Panel 3) bündelt den Fokus gezielt auf dem Krankheitserreger (76,2 % → 96,1 %) und hebt zugleich die Mini-Test-Genauigkeit von 90,3 % auf 95,7 %.</span>
</div>

> **Lektion aus Use Case 1:** Eine korrekte Klassenvorhersage („Infiziert“) allein genügt nicht; erst **Grad-CAM** macht sichtbar, wie gezielt das feinangepaßte Netz tatsächlich auf den Krankheitserreger blickt!
<!-- notes -->
Genau dieses Ergebnis unterstreicht, warum reine Genauigkeitstabellen bei Bildmodellen nicht ausreichen: Eine korrekte Klassenvorhersage beweist noch nicht, daß das Netz aus dem fachlich richtigen Grund entschieden hat!
:::

Läßt sich die grobe 7 × 7-Auflösung von `Grad-CAM` auf `MobileNetV2` weiter verfeinern? In **[Vorlesung 08](/08-computer-vision-cnn/)** haben wir neben `CompactMalariaCNN` (16 × 16-Auflösung in Block 3) bereits den **Vision Transformer (`ViT-Tiny`)** [@dosovitskiy2021vit] auf exakt demselben strengen Patienten-Split trainiert (96,6 % Test-Accuracy, 97,0 % Recall, live inspizierbar in `08_vit_layer_xray`). Bevor wir die Mathematik der **Transformer-Architektur in Vorlesung 10** im Detail herleiten, genügt hier die klare visuelle Gegenüberstellung auf **derselben infizierten Blutzelle** (Abbildung 10):
1. **Bild in feine Kacheln (*Patches*) zerlegen:** Statt wie ein CNN kleine 3 × 3-Filter Schritt für Schritt über Nachbarpixel zu schieben, zerschneidet `ViT-Tiny` das 224 × 224-Zellbild in ein Schachbrett aus **14 × 14 = 196 Bildkacheln à 16 × 16 Pixel** (selbstüberwachte Vision Foundation Models wie **`DINOv2`** [@oquab2024dinov2], auf 142 Millionen Bildern ohne menschliche Labels trainiert, nutzen dasselbe Prinzip mit noch feineren 14 × 14-Pixel-Kacheln).
2. **Aufmerksamkeits-Gewichte zwischen allen Kacheln (*Self-Attention*):** Das Netz vergleicht in jeder Schicht jede Bildkachel direkt mit allen anderen Kacheln (das mathematische Key/Value-Grundprinzip solcher dynamischen *Fast-Weight*-Verknüpfungen führte **Jürgen Schmidhuber bereits 1991/1992** ein [@schmidhuber1992fastweights], bevor **Vaswani et al., 2017** [@vaswani2017attention] daraus den modernen Softmax-Transformer formten) und berechnet für das Klassifikations-Token `[CLS]`, wie stark jede Kachel in das Gesamturteil einfließt.
3. **Mehrere parallele „Suchscheinwerfer“ (*Multi-Head Self-Attention*) und 12-Block-Rollout:** In der letzten Schicht (Block 12) arbeiten **drei parallele Aufmerksamkeits-Köpfe (`Head 1` bis `Head 3`)**, die unterschiedliche Teilkontraste erfassen (Abbildung 10, Panels 2 bis 4). Kombiniert man den Aufmerksamkeitsfluß über alle 12 Transformer-Blöcke zum **12-Block Attention Rollout** (Panel 5), leuchtet der dunkelrote Fokus punktgenau über dem violetten *Plasmodium*-Einschluß auf (Vorhersage: **97,3 % Infiziert**)!

Weil diese Aufmerksamkeits-Karten nicht erst nachträglich per Gradient geschätzt werden, sondern direkter Bestandteil der Vorwärtsrechnung sind, bildet Abbildung 10 zugleich die nahtlose Brücke zu **Vorlesung 10 (*Sequentielle Daten, Transformer & LLMs*)**!

:::slides-and-book{minutes="2.5" subtitle="Kontrast CNN vs. Vision Transformer & Brücke zu Vorlesung 10" title="Schärfer als 7×7-Grad-CAM: Multi-Head Self-Attention mit ViT-Tiny (VL 08)"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/09-vit-attention-heads.png" alt="Fünfteilige Visualisierung unseres ViT-Tiny aus Vorlesung 08 (96,6 % Patienten-Test-Accuracy) auf derselben infizierten Malaria-Blutzelle wie in Abbildung 9: 1. Originalzelle 224x224; 2. bis 4. die drei parallelen Self-Attention-Köpfe (Head 1 bis Head 3) in Block 12 auf 14x14 Patches; 5. der 12-Block Attention Rollout mit punktgenauem rotem Fokus auf dem violetten Parasiten (Vorhersage 97,3 % Infiziert)" />
<span class="ml-caption"><strong>Abbildung 10:</strong> Direkte Visualisierung der <strong>Multi-Head Self-Attention</strong> (Block 12, <code>Head 1</code> bis <code>Head 3</code>) und des <strong>12-Block Attention Rollout</strong> unseres <code>ViT-Tiny</code> [@dosovitskiy2021vit] aus <strong>Vorlesung 08</strong> (96,6 % Patienten-Test-Accuracy, 97,0 % Recall) auf derselben Malariazelle wie in Abbildung 9 (weiterführend selbstüberwacht mit <code>DINOv2</code> [@oquab2024dinov2]).</span>
</div>

> **Brücke zu Vorlesung 10:** Derselbe **Multi-Head-Self-Attention-Mechanismus**, mit dem `ViT-Tiny` (und selbstüberwachte Foundation Models wie `DINOv2` [@oquab2024dinov2]) hier gezielt den Parasiten vom Zellplasma trennt, ermöglicht großen Sprachmodellen ab nächster Woche, in langen Sätzen Grammatik, Bezüge und Fachkontext zu verknüpfen!
<!-- notes -->
Vergleichen Sie die Schärfe des 12-Block Attention Rollout auf 14×14 Patches direkt mit der 7×7-Grad-CAM-Karte von MobileNetV2 auf derselben Zelle: Beide Verfahren stammen aus völlig verschiedenen Architekturen und bestätigen denselben Parasitenfleck rechts im Zellinneren!
:::

#### Überblick: Die vier visuellen XAI-Verfahren dieser Vorlesung im Direktvergleich

Bevor Sie die vier Bildverfahren im interaktiven Labor selbst ausprobieren, faßt die folgende Tabelle kurz zusammen, **was** jedes Verfahren zeigt und **wie** es intern arbeitet:

| Visuelles Verfahren | Was zeigt es? | Wie funktioniert es? | Stärke & Grenze |
|---|---|---|---|
| **1. Reine Feature Maps** (CNN-Zwischenschichten) | Aktivierungsbild einzelner Faltungsfilter (früh 112×112, mittel 28×28, tief 7×7) | Reiner **Vorwärtsdurchlauf** (`register_forward_hook`), keine Gradienten nötig | Zeigt klar die Hierarchie von Kanten zu Texturen; frühe Karten sind nicht klassenbezogen, tiefe verteilen sich auf 1.280 Kanäle |
| **2. Pixel-Saliency & Sanity-Check** [@simonyan2014saliency; @adebayo2018sanity] | Empfindlichkeit des Klassenscores auf jedes einzelne Eingabepixel | **Rückwärtsdurchlauf** bis zur Eingabe ($\lvert\partial y^c / \partial x_{u,v}\rvert$); Zufallstest prüft Modelltreue | Pixelgenau, aber roh stark verrauscht; geglättete Varianten wie `Guided Backprop` täuschen oft als bloßer Kantenfilter |
| **3. `Grad-CAM`** [@selvaraju2017gradcam] | Klassenbezogene Aufmerksamkeits-Heatmap auf dem Originalbild | Gewichtet alle tiefen Feature Maps mit ihrem mittleren **Rückwärts-Gradienten** $\alpha_k^c$ und wendet `ReLU` an | Besteht den Zufallstest und läuft auf jedem CNN (`MobileNetV2`, `CompactMalariaCNN`); Auflösung durch letztes Raster begrenzt (7×7 bzw. 16×16) |
| **4. ViT Multi-Head Self-Attention & Rollout** [@dosovitskiy2021vit] | Welche 14×14-Bildkacheln das `[CLS]`-Token beim Urteil heranzieht | **Vorwärts-Aufmerksamkeitsgewichte** der parallelen Köpfe (Block 12) bzw. verkettet über alle 12 Blöcke (*Rollout*) | Direkt im Transformer enthalten und schärfer als 7×7-Grad-CAM; funktioniert spezifisch für Transformer-Architekturen |

*Orientierung über die Vorlesung hinaus:* In weiterführenden Bild-XAI-Projekten begegnen Ihnen zusätzlich Störungs- und Integralverfahren wie **Occlusion Sensitivity** (systematisches Abdecken kleiner Bildfenster und Messen des Score-Abfalls [@zeiler2014visualizing]), **Integrated Gradients** (Aufsummieren der Pixel-Gradienten entlang eines Pfades vom Schwarzbild zum Eingabebild [@sundararajan2017ig]) sowie **Layer-wise Relevance Propagation (LRP)** (schichtenweises Rückverteilen des Klassenscores auf die Eingabepixel [@bach2015lrp]). Für den praktischen Alltag mit CNNs und Vision Transformern decken die vier Verfahren in der Tabelle bereits den entscheidenden Kern ab.

#### Interaktives Experiment zu Use Case 1: Vision-XAI-Röntgenlabor (`MobileNetV2`, `CompactMalariaCNN` & `ViT-Tiny`)

Verfolgen Sie nun im vertrauten Schichten-Design aus Vorlesung 08 (`08_cnn_layer_xray` und `08_vit_layer_xray`) auf **exakt denselben ungesehenen Malaria-Testzellen** (plus unserer Demo-Zelle aus Use Case 1), **in welcher Schicht XAI tatsächlich ansetzt**: Wählen Sie oben eines der drei Modelle (`MobileNetV2`, `CompactCNN` oder `ViT-Tiny`). Die vorgelagerten Vorverarbeitungs-Schichten aus Vorlesung 08 erscheinen **grau schraffiert**; aktiv und anklickbar sind genau die XAI-Schritte in der **allerletzten Schicht** (`features[-1]` 7×7 bei `MobileNetV2`, `Block 3` 16×16 bei `CompactCNN`, `Block 12` 14×14 bei `ViT-Tiny`), jeweils abgeschlossen durch den **Abdecktest (*Occlusion*)** für genau dieses Modell:

:::marimo{title="Interaktives Vision-XAI-Röntgenlabor: MobileNetV2, CompactCNN & ViT-Tiny (NIH Malaria)" source="/notebooks/marimo/09_vision_xai_explorer.py" height="635" description="Wählen Sie auf exakt denselben Malaria-Testzellen wie in VL 08 getrennt zwischen MobileNetV2 (7x7), CompactMalariaCNN (16x16) und ViT-Tiny (14x14): Vorverarbeitungs-Schichten sind grau schraffiert, aktiv sind die echten XAI-Schritte in der letzten Schicht plus modellagnostischer Abdecktest (Occlusion)."}
:::

:::slides-only{minutes="3.5" subtitle="Fortsetzung zu VL 08: Vorverarbeitung grau schraffiert, letzte XAI-Schicht aktiv"}
### Vision-XAI-Röntgenlabor: MobileNetV2, CompactCNN & ViT-Tiny
<iframe src="/marimo/09_vision_xai_explorer/index.html?embed=slide" title="Interaktives Vision-XAI-Röntgenlabor für MobileNetV2, CompactMalariaCNN und ViT-Tiny auf den NIH-Malaria-Zellen aus VL 08" class="ml-demo-iframe"></iframe>

> **Drei Aha-Klicks im Labor:** **(1)** Die grau schraffierten Schichten zeigen sofort, wo VL 08 vorverarbeitet und ab welcher **letzten Schicht** XAI ansetzt (`7×7` vs. `16×16` vs. `Block 12`). **(2)** Bei `MobileNetV2` und `CompactCNN` klicken Sie **`▶ Schritt für Schritt`** durch `Aᵏ → α → α·A → Σ → ReLU → Abdecktest`. **(3)** Schalten Sie oben auf `ViT-Tiny` um für `Block 12 (3 Heads) → 12-Block-Rollout → Abdecktest`!
<!-- notes -->
Glasklare Fortsetzung zu 08_cnn_layer_xray und 08_vit_layer_xray: Dieselben ungesehenen Blutzellen, drei sauber getrennte Modelle ohne Vermischung. Die vorgelagerten Schichten aus VL 08 sind grau schraffiert; aktiv ist ausschließlich die letzte Schicht, in der Grad-CAM bzw. Self-Attention ansetzt, plus der Abdecktest als Gegenprobe.
:::

---

### Use Case 2 (Kredit-Scoring): SHAP-, Proxy- und Fairness-Audit auf `UCI Statlog German Credit`

Wechseln wir nun in die Finanzpraxis: Eine Bank möchte Privatkreditanträge anhand von 18 sachlichen Finanz-, Vertrags- und Lebensmerkmalen vorprüfen. Als Datenbasis dient der offizielle **UCI Statlog German Credit Datensatz** von **Hans Hofmann (Universität Hamburg, 1994, Lizenz CC BY 4.0)** [@hofmann1994germancredit] mit **1.000 realen Kreditverträgen** (700 ordnungsgemäße Rückzahlungen, 300 Zahlungsausfälle; historische Geschlechts- und Herkunftscodes wurden vorab entfernt). In seiner Dokumentation spezifizierte Hofmann eine **asymmetrische 5 : 1-Kostenmatrix**: Ein unerkannter Zahlungsausfall verursacht der Bank fünfmal höhere Kosten als die entgangene Marge eines fälschlich abgelehnten guten Kunden (**Vorlesung 06**).

Rechtlich fällt dieses System unter **Stufe 2 (Hochrisiko-KI nach EU AI Act Anhang III Nr. 5b, verbindliche Übergangsfrist bis 2. Dezember 2027)** sowie bereits heute unmittelbar unter **Artikel 22 DSGVO (Schutz vor rein automatisierten Einzelentscheidungen mit erheblicher Wirkung ohne Begründung, Einspruchsrecht und menschliche Überprüfung)** [@eu2024aiact; @eu2026omnibus; @eu2016gdpr; @eugh2023schufa]. Führen wir das Audit systematisch in vier Schritten durch:

#### 1. Ausgangslage und Rudin-Check auf dem Testset

Auf einem stratifizierten 75 / 25-Split (750 Trainingsfälle, 250 ungesehene Testfälle) vergleichen wir zunächst gemäß **Rudin (2019)** [@rudin2019stop] das transparente Referenzmodell mit dem Baum-Ensemble:
- **Logistische Regression (*Glass-Box*):** 72,8 % Gesamt-Accuracy, **ROC-AUC = 0,770**.
- **Gradient Boosting (*Black-Box*, 150 Bäume der Tiefe 3):** **75,2 % Gesamt-Accuracy**, **ROC-AUC = 0,793**.

Entscheidet sich die Bank wegen der +2,3 AUC-Punkte für Gradient Boosting, liefert `TreeSHAP` (Abbildungen 4 und 5) für jeden Einzelfall die exakte Aufschlüsselung der 18 Merkmalsbeiträge. Doch reicht eine solide Gesamt-Accuracy von 75,2 % für die Freigabe aus?

#### 2. Überraschender Gruppen-Befund: Was der Gesamtdurchschnitt verdeckt

Teilen wir das Testset für die Pflichtprüfung nach **Art. 10, Art. 13 & Art. 4a EU AI Act** in **Berufseinsteiger (Alter ≤ 25 Jahre)** und **Etablierte (Alter > 25 Jahre)** auf (Ausfall-Basisraten im 250er-Testsplit: **42,6 % vs. 27,1 %**; im Gesamtdatensatz $n = 1.000$: **42,1 % vs. 27,2 %**), offenbart die Konfusionsmatrix bei der einheitlichen Standardschwelle $\tau = 0{,}50$ eine drastische Schieflage (Abbildung 11, Panel 1):
- **Bewilligungsquote (*Demographic Parity*):** Nur **57,4 %** der jungen Antragsteller erhalten eine Zusage, gegenüber **85,7 %** der Etablierten (−28,3 Prozentpunkte).
- **Fehlablehnung zuverlässiger Zahler (FPR / *Equal Opportunity*):** Unter den jungen Antragstellern, die ihren Kredit **tatsächlich pünktlich zurückzahlen (`y_true = 0`)**, werden **37,0 %** fälschlich als Ausfallrisiko abgelehnt, unter zuverlässigen Etablierten dagegen nur **5,4 %** (**fast siebenmal häufiger!**).
- Senkt die Bank die Risikoschwelle wegen Hofmanns 5 : 1-Kostenmatrix pauschal für alle auf $\tau = 0{,}35$, steigt die Fehlablehnung kreditwürdiger Berufseinsteiger sogar auf **48,1 %** (fast jeder zweite solide junge Kunde wird abgewiesen!).

:::slides-only{minutes="2.5" subtitle="Use Case 2 (Tabellarisch): Hochrisiko-Kreditprüfung nach EU AI Act Anhang III Nr. 5b"}
### Use Case 2 (Kredit-Scoring): Was die Gesamt-Accuracy auf UCI German Credit verdeckt
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Ausgangslage &amp; Modellwahl [@hofmann1994germancredit]</strong>
<ul>
<li><strong>Datenbasis:</strong> 1.000 reale Kreditverträge (18 sachliche Merkmale, 70 % Rückzahlung / 30 % Ausfall, Split 750 / 250).</li>
<li><strong>Rudin-Check [@rudin2019stop]:</strong> Logistische Regression erreicht AUC 0,770, Gradient Boosting <strong>AUC 0,793</strong> (75,2 % Gesamt-Accuracy).</li>
<li><strong>Rechtsklasse:</strong> Hochrisiko-KI (Anhang III Nr. 5b) + DSGVO Art. 22.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Gruppen-Audit bei Schwelle τ = 0,50 (Testset n = 250)</strong>
<ul>
<li><strong>Ausfall-Basisrate:</strong> 42,6 % (≤ 25 J.) vs. 27,1 % (&gt; 25 J.) im Testset (gesamt n = 1.000: 42,1 % vs. 27,2 %).</li>
<li><strong>Bewilligungsquote:</strong> 57,4 % (Jung) vs. 85,7 % (Etabliert).</li>
<li><strong>Fehlablehnung guter Zahler (FPR):</strong> <strong>37,0 %</strong> aller zuverlässig zahlenden Berufseinsteiger werden abgewiesen vs. <strong>5,4 %</strong> bei Etablierten (<strong>fast 7× höher!</strong>).</li>
</ul>
</div>
</div>
</div>

> **Zentrale Diagnose:** Eine solide Gesamt-Accuracy von 75,2 % verschleiert, daß über ein Drittel aller tatsächlich kreditwürdigen Berufseinsteiger durch das Raster fällt!
<!-- notes -->
Direkter Rückgriff auf Vorlesung 06: Gesamtdurchschnitte verdecken Fehlerkonzentrationen in kleineren Teilgruppen. Erst die getrennte Konfusionsmatrix je Altersgruppe legt diese Siebenfach-Lücke offen.
:::

#### 3. Proxy- und Schwellenwert-Experiment: Warum einfache Tricks nicht genügen

Abbildung 11 faßt unsere beiden technischen Reparaturversuche auf dem Datensatz zusammen:
1. **Spalte `age_years` aus dem Modell streichen (Panel 1 & 2, Testsplit $n = 250$):** Ohne `age_years` sinkt die Fehlablehnung guter junger Zahler bei $\tau = 0{,}50$ zwar von 37,0 % auf **22,2 %**, bleibt aber **2,5-mal so hoch** wie bei Etablierten (8,8 %). Der Grund: Beschäftigungsdauer, Wohnstatus (Miete), Berufsqualifikation, Unterhaltspflichtige und Kredithöhe rekonstruieren das Alter mit **ROC-AUC = 0,80** indirekt.
2. **Gruppenschwelle $\tau_{\text{Jung}}$ verschieben (Panel 3, 5-Fold CV auf allen $n = 1.000$ Fällen für glatte Kurven):** Wir tragen über alle Schwellen $\tau_{\text{Jung}} \in [0{,}32;\,0{,}80]$ (bei festem $\tau_{\text{Etabliert}} = 0{,}50$) alle **drei Fairness-Lücken** gleichzeitig auf: **(1) Bewilligungslücke** ($|\Delta\,\text{Bewilligung}|$, blau), **(2) Fehlablehnungslücke guter Zahler** ($|\Delta\,\text{FPR}|$, türkis) und **(3) Kalibrierungslücke unter Abgelehnten** ($|\Delta\,\text{PPV}|$, bernsteinfarben). Dabei zeigt sich das Unmöglichkeitstheorem in Reinform: Hebt man $\tau_{\text{Jung}}$ auf rund 0,65, verschwinden zwar Bewilligungs- und Fehlablehnungslücke (~0 %), doch genau dort reißt die Kalibrierungslücke $|\Delta\,\text{PPV}|$ auf rund 15 Prozentpunkte auf!

:::slides-and-book{minutes="3.0" subtitle="Empirischer Nachweis von Proxy-Rekonstruktion und Unmöglichkeitssatz" title="Ergebnisse des Fairness- & Proxy-Audits auf UCI German Credit"}
<div class="ml-diagram-lg ml-diagram-with-caption ml-diagram-tall-bq">
<img src="/figures/09-fairness-proxy-audit.png" alt="Dreiteilige Auswertung auf UCI German Credit: 1. Balkenvergleich der Fehlablehnung guter Zahler (FPR) bei Schwelle tau = 0,50 für Berufseinsteiger <=25 J. vs. Etablierte >25 J. auf dem 250er-Testset (mit Spalte Alter: 37,0 % vs. 5,4 %; nach Löschen der Spalte Alter: 22,2 % vs. 8,8 %, immer noch 2,5-mal höher); 2. Die stärksten Proxy-Merkmale, die das gelöschte Alter mit ROC-AUC = 0,80 rekonstruieren (Beschäftigungsdauer +6,5 %, Wohnstatus +6,2 %, Berufsqualifikation +3,9 %, Unterhaltspflichtige +3,3 %, Kredithöhe +2,6 %, Kredithistorie +2,0 %); 3. Die drei Fairness-Lücken (5-Fold CV, n = 1.000) über alle Risikoschwellen tau_Jung: Wo Bewilligungs- und FPR-Lücke bei tau_Jung ca. 0,65 gegen 0 fallen, springt die Kalibrierungslücke |Delta PPV| steil nach oben" />
<span class="ml-caption"><strong>Abbildung 11:</strong> Dreistufiges Audit auf <strong>UCI German Credit</strong> [@hofmann1994germancredit]: <strong>1.</strong> Ohne <code>age_years</code> bleibt auf dem Testset (n = 250) eine 2,5× höhere Fehlablehnung guter junger Zahler; <strong>2.</strong> Proxy-Merkmale rekonstruieren das Alter mit AUC = 0,80; <strong>3.</strong> in der 5-Fold-CV (n = 1.000) bringt keine Schwelle τ<sub>Jung</sub> alle drei Fairness-Lücken (Bewilligung, FPR, PPV) zugleich auf 0 [@chouldechova2017fair; @kleinberg2017tradeoffs].</span>
</div>

> **Befund:** Weder das bloße Löschen der Altersspalte (2,5×-Lücke bleibt über Proxys) noch ein einzelner Schwellenwert $\tau$ schließt alle drei Lücken (**Bewilligung**, **Fehlablehnung**, **Kalibrierung**) zugleich; nötig ist ein **gestufter Entscheidungsprozeß aus Modell-Score, menschlicher Prüfung in Grenzfällen und klarer Rückmeldung**.
<!-- notes -->
Panel 3 rechts macht alle drei Lücken auf einen Blick unterscheidbar: Blau = Unterschied in der Bewilligungsquote, Türkis = Unterschied in der Fehlablehnung zuverlässiger Zahler (FPR), Gelb = Unterschied in der Trefferquote unter Abgelehnten (PPV). Wo Blau und Türkis bei tau_Jung = 0,65 auf 0 fallen, steigt Gelb steil an!
:::

#### Interaktives Experiment zu Use Case 2: Proxy-Effekt, Unmöglichkeitstheorem & Drei-Zonen-Triage selbst prüfen

Überprüfen Sie alle Effekte aus Abbildung 11 direkt an den **250 echten Testanträgen unseres UCI German Credit Modells** (250er-Testsplit: 42,6 % vs. 27,1 %; Gesamtdatensatz $n = 1.000$: 42,1 % vs. 27,2 %): Die Farblegende oben im Diagramm unterscheidet **Berufseinsteiger ≤ 25 J. (Orange)** und **Etablierte > 25 J. (Petrol)**; ein **grünes Badge** markiert ein ausgeglichenes Kriterium ($|\Delta| \le 2{,}5\,\%$), ein **gelbes Badge** eine bestehende Fairness-Lücke. Beide Schwellenwert-Regler decken nun das gesamte Intervall von **0,00 bis 1,00** ab (einschließlich der Extremfälle 0,00 und 1,00). Schalten Sie links zwischen dem Modell **mit Spalte Alter** und **ohne Spalte Alter** um, testen Sie die vier Fairness-Schnellwahl-Knöpfe und vergleichen Sie sie direkt mit der **5. Schnellwahl „Drei-Zonen-Triage (< 0,30 / Grauzone / ≥ 0,65)“**:

:::marimo{title="Interaktiver Fairness-, Proxy- & Schwellenwert-Explorer (UCI German Credit)" source="/notebooks/marimo/09_fairness_threshold_explorer.py" height="640" description="Prüfen Sie auf 250 echten Testanträgen (Orange = Berufseinsteiger <= 25 J., Petrol = Etablierte > 25 J.) über den gesamten Bereich 0,00 bis 1,00, warum das Löschen von age_years eine 2,5-fache Fehlablehnungslücke hinterläßt, warum kein Schwellenwertpaar alle drei Fairness-Maße zugleich grün schaltet und wie die Drei-Zonen-Triage den Kreditantrag 21jähriger Berufsanfänger auffängt."}
:::

:::slides-only{minutes="3.5" subtitle="Empirischer Schwellenwert-, Proxy- und Drei-Zonen-Test auf 250 Kreditanträgen"}
### Fairness-, Proxy- & Schwellenwert-Explorer (UCI German Credit)
<iframe src="/marimo/09_fairness_threshold_explorer/index.html?embed=slide" title="Interaktiver Fairness-, Proxy- und Schwellenwert-Explorer auf 250 echten Testfällen des UCI German Credit Datensatzes" class="ml-demo-iframe"></iframe>

> **Drei Kernergebnisse im Experiment:** **(1)** Selbst ohne `age_years` bleibt die Fehlablehnung guter junger Zahler bei $\tau = 0{,}50$ **2,5× höher** (22,2 % vs. 8,8 %). **(2)** Es werden **nie alle 3 von 3 Fairness-Kriterien zugleich grün**. **(3)** Die **Drei-Zonen-Triage** fängt den **Kreditantrag 21jähriger Berufsanfänger** in der Grauzone per `TreeSHAP` auf!
<!-- notes -->
Im Hörsaal in 30 Sekunden demonstrierbar: Oben in der Leiste steht direkt die Farblegende (Orange = Berufseinsteiger, Petrol = Etablierte). Klicken Sie links auf „Gleiche Fehlablehn.“, springt τ_Jung auf 0,74 und Kriterium 1 sowie 2 werden grün, aber unten bei Kriterium 3 (PPV / Kalibrierung) bleibt die gelbe Lücke und TPR fällt auf 20 % vs. 38,2 %! Ein Klick auf Button 5 zeigt direkt die Wirkung der Drei-Zonen-Triage auf allen 250 Fällen.
:::

#### 4. Rechts- und geschäftskonforme Praxislösung: Drei Entscheidungszonen & kontrafaktische Rückmeldung

Wie gestaltet eine Bank aus diesem Diagnosebefund ein System, das sowohl wirtschaftlich tragfähig als auch mit **EU AI Act Art. 10 bis 14** und **DSGVO Art. 22** vereinbar ist? Statt alle Anträge an einer einzigen harten 50-%-Kante vollautomatisch in „Ja“ oder „Nein“ zu spalten, greifen **vier konkrete Bausteine** ineinander:

1. **Drei Entscheidungszonen statt harter 50-%-Automatik (*Dreibereichs-Triage mit Human-in-the-Loop*):** Wir teilen die vom Modell geschätzte Ausfallwahrscheinlichkeit $\hat{p}$ in drei klar geregelte Zonen ein (die Grenzen 30 % und 65 % orientieren sich direkt an der Kostenstruktur und am Unsicherheitsbereich des Modells):
   - **Zone 1 (Klares Niedrigrisiko, $\hat{p} < 0{,}30$):** Schnelle Direktzusage ohne Wartezeit (entlastet die Sachbearbeitung vom Großteil unkritischer Routineanträge).
   - **Zone 2 (Unsichere Grauzone, $0{,}30 \le \hat{p} < 0{,}65$):** **Keine automatische Ablehnung!** Jeder Antrag in diesem Übergangsbereich (darunter auch unser zuverlässig zahlender **Kreditantrag 21jähriger Berufsanfänger** bei 56,8 %!) geht zusammen mit seinem **`TreeSHAP`-Waterfall** an eine geschulte Kreditfachkraft (**Art. 14 EU AI Act**). Die Fachkraft sieht sofort, daß nur die Kombination aus jungem Alter und kurzfristigem Dispo-Saldo den Score gedrückt hat, und kann z. B. prüfen, ob der Dispo lediglich durch die Mietkaution der ersten Wohnung nach Studienabschluß entstand.
   - **Zone 3 (Hohes Risiko, $\hat{p} \ge 0{,}65$):** Ablehnungsvorschlag, verbunden mit dem gesetzlichen Recht aus **Art. 22 DSGVO**, den eigenen Standpunkt darzulegen und eine menschliche Zweitprüfung einzufordern.
2. **Aussagekräftigere Direktmerkmale statt grober Alters-Proxys:** Für Berufsanfänger ohne zehnjährige Kredithistorie sind aktuelle Zahlungsstrom-Nachweise (regelmäßiger Gehaltseingang und pünktliche Mietzahlungen der letzten 12 Monate oder eine Bürgschaft) wesentlich treffsicherer als pauschale Alters- und Wohndauer-Stellvertreter.
3. **Verständliche kontrafaktische Rückmeldung (*Was müßte sich am Antrag ändern?*):** Erhält ein Antragsteller keine Direktzusage, nennt das System statt eines undurchsichtigen Score-Werts konkrete, **selbst veränderbare Handlungsoptionen** [@wachter2017counterfactual], beim **Kreditantrag 21jähriger Berufsanfänger** etwa: *„Mit einer verkürzten Laufzeit von 12 statt 18 Monaten sinkt die Risikoschätzung von 56,8 % auf 31,4 %, oder nach Ausgleich des Girokontos auf ≥ 200 DM auf 46,5 %.“*
4. **Laufendes Untergruppen-Monitoring im Betrieb:** Monatliche Kontrolle der Fehlablehnungsraten (FPR), Bewilligungsquoten und SHAP-Haupttreiber getrennt nach Alters- und Kundengruppen, um schleichenden Daten-Drift frühzeitig zu korrigieren (**Vorlesung 06**).

#### 5. Direkt übernehmbare Python-Vorlage: `run_praxis_audit` für eigene Projekte

Damit Sie dieses vierstufige Audit (**Rudin-Vergleich**, **Permutation Importance auf Testdaten**, **exakte `TreeSHAP`-Prüfung** und **Gruppen-Fairness bei Schwelle $\tau$**) ohne Nachprogrammieren Eins-zu-eins in eigene Seminar-, Abschluß- und Praxisprojekte übernehmen können (vgl. auch den Projektleitfaden in **Anhang D**), bündelt die folgende Funktion alle vier Prüfschritte für beliebige binäre `scikit-learn`-Pipelines:

```python
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, roc_auc_score

def run_praxis_audit(
    blackbox_pipe, glassbox_pipe, X_train, X_test, y_test, group_mask_test, tau: float = 0.50
) -> dict:
    """Vollständiges 4-Stufen-Praxis-Audit (Rudin, Permutation, TreeSHAP, Gruppen-Fairness)."""
    # 1. Rudin-Check: Wie nah kommt die transparente Glass-Box an die Black-Box heran?
    p_bb = blackbox_pipe.predict_proba(X_test)[:, 1]
    p_gb = glassbox_pipe.predict_proba(X_test)[:, 1]
    rudin = {
        "glassbox_auc": round(float(roc_auc_score(y_test, p_gb)), 4),
        "blackbox_auc": round(float(roc_auc_score(y_test, p_bb)), 4),
    }

    # 2. Globale Permutation Feature Importance auf dem Testset (ohne Neutraining!)
    perm = permutation_importance(
        blackbox_pipe, X_test, y_test, scoring="roc_auc", n_repeats=30, random_state=42
    )
    top_perm = (
        pd.Series(perm.importances_mean, index=X_test.columns)
        .sort_values(ascending=False).head(5)
    )

    # 3. Lokale & globale TreeSHAP-Zerlegung inkl. exakter Summenprobe
    # Hinweis: Dense-Konvertierung & 3D-Guard für RandomForestClassifier (liefert 2 Klassen)
    prep, clf = blackbox_pipe.named_steps["prep"], blackbox_pipe.named_steps["clf"]
    X_tr_enc = prep.transform(X_train)
    X_te_enc = prep.transform(X_test)
    if hasattr(X_tr_enc, "toarray"):
        X_tr_enc, X_te_enc = X_tr_enc.toarray(), X_te_enc.toarray()
    explainer = shap.TreeExplainer(clf, X_tr_enc, model_output="probability")
    sv = explainer.shap_values(X_te_enc)
    if isinstance(sv, list):
        sv = sv[1]
    elif np.ndim(sv) == 3:
        sv = sv[:, :, 1]
    ev = explainer.expected_value
    base_val = float(ev[1] if np.ndim(ev) > 0 and len(ev) > 1 else np.mean(ev))
    assert np.allclose(base_val + sv.sum(axis=1), p_bb, atol=1e-5)

    # 4. Gruppen-Fairness-Audit bei Entscheidungsschwelle tau
    fairness_rows = []
    gruppen = [("Gruppe_A_Pruefgruppe", group_mask_test), ("Gruppe_B_Referenz", ~group_mask_test)]
    for name, mask in gruppen:
        y_hat = (p_bb[mask] >= tau).astype(int)  # 1 = Risiko-Warnung / Ablehnung
        tn, fp, fn, tp = confusion_matrix(y_test[mask], y_hat, labels=[0, 1]).ravel()
        fairness_rows.append({
            "gruppe": name, "n": int(mask.sum()), "basisrate": round(float(y_test[mask].mean()), 3),
            "bewilligung": round(float((y_hat == 0).mean()), 3),  # 1. Demographic Parity
            "fpr_gute_zahler": round(float(fp / max(fp + tn, 1)), 3),  # 2. Equal Opportunity
            "ppv_risiko": round(float(tp / (tp + fp)), 3) if (tp + fp) > 0 else None,  # 3. Predictive Parity
        })
    return {"rudin_auc": rudin, "top_permutation_auc_drop": top_perm.round(4).to_dict(),
            "fairness_bei_tau": pd.DataFrame(fairness_rows)}
```

**Selber ausprobieren (Lokal mit `uv sync` auf GPU / Apple Silicon `MPS` oder auf Google Colab):**
- **Übungs-Notebook (Malaria Grad-CAM + German Credit SHAP & Fairness):** [`notebooks/exercises/09_xai_gradcam_shap_fairness.ipynb`](/notebooks/exercises/09_xai_gradcam_shap_fairness.ipynb) ([Direkt in Google Colab öffnen](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/exercises/09_xai_gradcam_shap_fairness.ipynb))
- **Vollständiges Lösungs-Notebook:** [`notebooks/solutions/09_xai_gradcam_shap_fairness_loesung.ipynb`](/notebooks/solutions/09_xai_gradcam_shap_fairness_loesung.ipynb) ([Lösung in Google Colab öffnen](https://colab.research.google.com/github/JensKohl/data-science-ml-ai/blob/main/notebooks/solutions/09_xai_gradcam_shap_fairness_loesung.ipynb))

:::slides-only{minutes="2.5" subtitle="Wie Modell, Mensch und verständliche Rückmeldung rechtskonform zusammenwirken"}
### Vom Befund zur Lösung: Drei Entscheidungszonen & Kontrafaktische Rückmeldung
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>1. Drei Entscheidungszonen statt harter 50-%-Kante</strong>
<ul>
<li><strong>Zone 1 (Niedriges Risiko, p̂ &lt; 30 %):</strong> Schnelle Direktzusage für klare Routinefälle.</li>
<li><strong>Zone 2 (Unsichere Grauzone, 30 % ≤ p̂ &lt; 65 %):</strong> <strong>Keine Automatik-Ablehnung</strong>, sondern Prüfung durch Fachkraft <strong>mit SHAP-Waterfall</strong> (Art. 14 AI Act [@eu2024aiact]).</li>
<li><strong>Zone 3 (Hohes Risiko, p̂ ≥ 65 %):</strong> Ablehnungsvorschlag mit Einspruchs- und Zweitprüfungsrecht (DSGVO Art. 22 [@eu2016gdpr]).</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>2. Kontrafaktisches Feedback &amp; bessere Merkmale</strong>
<ul>
<li><strong>Was heißt kontrafaktisches Feedback [@wachter2017counterfactual]?</strong> Konkrete Auskunft, welche <strong>kleinste machbare Änderung</strong> am Antrag zur Zusage führt (Kreditantrag 21jähriger Berufsanfänger: Laufzeit 18 → 12 Mon. senkt Risiko von 56,8 % auf 31,4 %).</li>
<li><strong>Direkte Daten &amp; Monitoring:</strong> Aktueller Gehalts-/Mietfluß statt Alters-Proxys; monatliche FPR-Kontrolle je Gruppe.</li>
</ul>
</div>
</div>
</div>

> **Praxis-Gewinn:** Unser zuverlässig zahlender **Kreditantrag 21jähriger Berufsanfänger** (56,8 %) wird nicht mehr in zwei Sekunden vollautomatisch aussortiert, sondern landet in **Zone 2** mit transparentem `TreeSHAP`-Profil bei einer Kreditfachkraft!
<!-- notes -->
Auf dieser Folie sieht man, wie sich Mathematik, Geschäftslogik und Recht sauber ergänzen: Die drei Zonen verhindern blinde Vollautomatik in Grenzfällen, und das kontrafaktische Feedback gibt abgelehnten Kunden konkrete, veränderbare Stellschrauben an die Hand.
:::

---

## Zusammenfassung

*Stufe 2: 6-Punkte-Praxis-Checkliste für vertrauenswürdige ML-Projekte*

:::slides-only{layout="section" minutes="0.5"}
# 5. Zusammenfassung & Ausblick
## 6-Punkte-Praxis-Checkliste & Brücke zu Teil IV (Transformer & LLMs)
:::

### 6-Punkte-Praxis-Checkliste: Vertrauenswürdige ML-Projekte von Tag 1 an

Nutzen Sie die folgende Übersicht (zusammen mit der obigen Python-Vorlage `run_praxis_audit` und der Bildfunktion `gradcam_pytorch`) als verbindlichen Prüfrahmen für eigene Seminar-, Abschluß- und Praxisprojekte (**[Anhang D](/anhang-d-projektarbeit/)**):

| Prüfschritt | Konkrete Leitfrage ans eigene Projekt | Passendes Werkzeug aus Vorlesung 09 |
|---|---|---|
| **1. Rechts- & Risikoklasse klären** | Ist der Einsatzzweck nach **Art. 5 EU AI Act verboten** (*unterschwellige Manipulation, Ausnutzen Verwundbarer, Social Scoring, Emotionserkennung in Job/Hochschule, ungezieltes Gesichts-Scraping, biometrische Echtzeit-Fernidentifikation, reine Profiling-Straftatprognose, nicht-einvernehmliche intime Deepfakes/CSAM*)? Oder fällt er unter **Hochrisiko** (Anhang I: z. B. Medizinprodukte; Anhang III: HR, Bildung, Kredit-Scoring) bzw. **DSGVO Art. 22**? | Risikopyramide [@eu2024aiact; @eu2026omnibus], Drei-Zonen-Triage mit *Human-in-the-Loop* (Art. 14) & Einspruchsweg nach Art. 22 DSGVO [@eu2016gdpr; @eugh2023schufa] |
| **2. Daten- & Zielvariablen-Audit** | Fehlen historisch abgelehnte Gruppen (*Reject Inference*)? Messen wir nur vergangene Ausgaben statt echten Bedarf (*Label Bias*)? Gibt es Standort- oder Geräte-Marker (`PORTABLE` [@zech2018pneumonia])? | Explorative Untergruppen-Analyse (VL 02), zweckgebundene Prüfdaten nach Art. 4a AI Act [@eu2026omnibus] & Standort-/Patienten-Split (VL 06/08) |
| **3. Rudin-Check vor Black-Box** | Wie dicht kommt auf strukturierten Tabellen eine direkt einsehbare **Logistische Regression** oder ein flacher Baum an das komplexe Ensemble heran? | Fairer Test-Vergleich Glass-Box vs. Black-Box in `run_praxis_audit` (Stufe 1) [@rudin2019stop] |
| **4. Modelltreues XAI + Zufallstest** | Nutzen globale Treiber und Einzelfall-Entscheidungen echte Fachmerkmale, oder verläßt sich das Modell auf einen **Clever-Hans-Shortcut**? | Tabellen: **Permutation Importance** + **`TreeSHAP`** in `run_praxis_audit` [@lundberg2020treeshap]; Bilder: **`Grad-CAM`** (`gradcam_pytorch`) [@selvaraju2017gradcam] / Attention + Zufallstest [@adebayo2018sanity] |
| **5. Untergruppen- & Proxy-Fairness** | Wie stark weichen Bewilligungsquote, Fehlablehnung (FPR) und Kalibrierung (PPV) bei Schwelle $\tau$ zwischen Gruppen ab, und welche **Proxy-Spalten** wirken indirekt weiter? | Getrennte Gruppen-Raten in `run_praxis_audit` (Stufe 4) + dokumentierte Zielwahl durch Fachexperten [@chouldechova2017fair; @barocas2023fairml] |
| **6. Umsetzbare Kommunikation** | Formulieren wir sauber modellbezogen statt scheinkausal und nennen Betroffenen **selbst veränderbare** Handlungsoptionen? | *„Für das Modell verschiebt …“* + **umsetzbare kontrafaktische Erklärung** [@wachter2017counterfactual] |

:::slides-only{minutes="2.5" subtitle="Zusammenfassung für Studium, Forschung und Beruf"}
### 6-Punkte-Checkliste für vertrauenswürdige ML-Projekte

| # | Prüfschritt | Konkrete Maßnahme |
|---|---|---|
| **1** | **Verbote &amp; Risikoklasse prüfen** | **Art. 5 Verbote** (Social Scoring, Manipulation, Emotionserkennung Job/Uni, Gesichts-Scraping), **Hochrisiko** (Anhang I/III [@eu2024aiact; @eu2026omnibus]) &amp; **DSGVO Art. 22** [@eu2016gdpr] vor Projektstart klären |
| **2** | **Daten &amp; Zielgröße auditieren** | Auf Auswahl-Bias (*Reject Inference*), verzerrte Ersatz-Labels und Geräte-Artefakte [@zech2018pneumonia] prüfen |
| **3** | **Rudin-Check durchführen** | Auf Tabellen immer zuerst ein **Glass-Box-Modell** als transparente Referenz trainieren [@rudin2019stop] |
| **4** | **Shortcuts per XAI aufdecken** | Tabellen: **Permutation Importance + `TreeSHAP`** [@lundberg2020treeshap]; Bilder: **`Grad-CAM`** [@selvaraju2017gradcam] + Zufallstest [@adebayo2018sanity] |
| **5** | **Gruppen-Fehlerraten messen** | Nicht blind Spalten löschen; Bewilligung, FPR &amp; PPV getrennt je Gruppe prüfen und Zielwahl begründen [@chouldechova2017fair] |
| **6** | **Mensch &amp; Feedback einbinden** | Grenzfälle in **Grauzone** durch Fachkräfte prüfen und **veränderbare Kontrafakten** [@wachter2017counterfactual] nennen |

> **Abschluß von Teil III:** Sie beherrschen nun sowohl den Aufbau tiefer Netze in PyTorch (VL 07/08) als auch die methodische, ethische und rechtliche Prüfung ihrer Entscheidungen!
<!-- notes -->
Diese sechs Schritte fassen den gesamten Praxiswert von Vorlesung 09 zusammen und bilden zugleich die Qualitätsleitlinie für jedes studentische Abschlußprojekt (Anhang D).
:::

---

## Ausblick

*Über Vorlesungsniveau hinaus: Concept-based XAI, Mechanistische Interpretierbarkeit & Differential Privacy*

Wohin entwickelt sich die aktuelle Forschung zu erklärbarer und vertrauenswürdiger KI, insbesondere mit Blick auf **Teil IV (*Generative AI, Sprachmodelle & Agenten*, ab [Vorlesung 10](/10-sequenzen-transformer-llm/))**?

1. **Begriffsbasierte Erklärungen (*Concept-based XAI / TCAV*, Kim et al., ICML 2018 [@kim2018tcav]):** Ärztinnen und Ingenieure denken nicht in Einzelpixeln oder Kanalnummern, sondern in menschlichen Fachkonzepten (*„Ringstruktur im Zellinneren“*, *„Zellmembran verformt“*). **Testing with Concept Activation Vectors (`TCAV`)** lernt aus wenigen Beispielbildern eine Richtung für einen Fachbegriff direkt im Aktivierungsraum des Netzes und mißt quantitativ, wie empfindlich eine Klassenvorhersage von diesem Konzept abhängt [@kim2018tcav].
2. **Mechanistische Interpretierbarkeit großer Sprachmodelle (*Mechanistic Interpretability*, Templeton et al. / Anthropic 2024 [@templeton2024monosemanticity]):** In großen Sprachmodellen (**[Vorlesung 10](/10-sequenzen-transformer-llm/) & [11](/11-generative-ai-praxis/)**) mit Hunderten Milliarden Gewichten reagiert ein einzelnes künstliches Neuron oft auf mehrere völlig verschiedene Themen gleichzeitig (*Polysemantik*). Mit **dünnbesetzten Autoencodern (*Sparse Autoencoders*, SAEs)** gelang es **2024** erstmals an großen Produktions-Sprachmodellen (*Claude 3 Sonnet*), Millionen sauber getrennte, menschlich deutbare **interne Bedeutungskonzepte (*Monosemantic Features*)** freizulegen, etwa Konzepte für Sicherheitslücken in Programmcode, Täuschungsversuche oder bestimmte Fachdomänen, und diese im Experiment gezielt zu verstärken oder zu dämpfen [@templeton2024monosemanticity]!
3. **Beweisbarer Datenschutz (*Differential Privacy*, Dwork, McSherry, Nissim & Smith 2006 [@dwork2006dp]):** Sehr große Modelle können seltene Trainingsbeispiele (z. B. eine außergewöhnliche Patientenakte) beinahe wörtlich speichern. **Differential Privacy** fügt bei Auswertungen oder direkt beim Gradientenabstieg (`DP-SGD`) mathematisch kalibriertes Zufallsrauschen hinzu und garantiert dadurch beweisbar, daß aus dem fertigen Modell nicht zurückgeschlossen werden kann, ob die Daten einer bestimmten Einzelperson im Trainingsdatensatz enthalten waren [@dwork2006dp].

Damit starten wir nächste Woche in **Teil IV (*Generative AI, Agenten & Praxis*)** und klären in **[Vorlesung 10 (*Sequentielle Daten, Transformer & wie LLMs entstehen*)](/10-sequenzen-transformer-llm/)**, wie Maschinen Reihenfolge, Kontext und Sprache verarbeiten und wie aus frühen *Fast-Weight*-Ideen (**Schmidhuber, 1991/1992** [@schmidhuber1992fastweights]) und der **Transformer-Architektur** (**Vaswani et al., 2017** [@vaswani2017attention]) die heutige Welt großer Sprachmodelle entstanden ist.

:::slides-only{minutes="2.5" subtitle="Aktuelle Forschung & Übergang zu Teil IV (Generative AI & LLMs)"}
### Ausblick & Brücke zu Vorlesung 10: Von Pixel-Heatmaps in das Innere von LLMs
<div class="ml-cols">
<div class="ml-stack">
<div class="ml-card">
<strong>Drei aktuelle Forschungsrichtungen</strong>
<ul>
<li><strong>Concept-based XAI (<code>TCAV</code> [@kim2018tcav]):</strong> Erklärt Modelle direkt in menschlichen Fachbegriffen (<em>„Ringstruktur“</em>) statt über Einzelpixel.</li>
<li><strong>Mechanistische Interpretierbarkeit [@templeton2024monosemanticity]:</strong> <em>Sparse Autoencoders</em> legen in Milliarden-Parameter-LLMs Millionen eindeutige Bedeutungs-Konzepte frei.</li>
<li><strong>Differential Privacy [@dwork2006dp]:</strong> Kalibriertes Rauschen verhindert beweisbar Rückschlüsse auf einzelne Trainingspersonen.</li>
</ul>
</div>
</div>
<div class="ml-stack">
<div class="ml-card">
<strong>Start Teil IV nächste Woche: Vorlesung 10</strong>
<ul>
<li><strong>Neuer Datentyp Sequenzen:</strong> Sprache, Zeitreihen, Musik &amp; Programmcode, in denen die <strong>Reihenfolge</strong> über den Sinn entscheidet.</li>
<li><strong>Self-Attention &amp; Transformer:</strong> Von frühen <em>Fast Weights</em> (1992 [@schmidhuber1992fastweights]) zum Transformer (2017 [@vaswani2017attention]), Tokenisierung &amp; Embeddings (VL 03).</li>
<li><strong>Wie ein LLM entsteht:</strong> Pre-Training → Fine-Tuning → RLHF → Inferenz &amp; Temperatur.</li>
</ul>
</div>
</div>
</div>

> **Nächste Woche in Vorlesung 10:** Wir sehen, wie aus derselben **Self-Attention**, die heute in `ViT-Tiny` den Malaria-Parasiten lokalisiert hat, das Herzstück moderner großer Sprachmodelle entsteht!
<!-- notes -->
Schöner Gesamtbogen über den Kurs: Teil I (Daten & unüberwachtes Lernen), Teil II (Überwachtes Lernen & Evaluation) und Teil III (Deep Learning & Verantwortung) stehen; ab nächster Woche bauen wir darauf Transformer, LLMs, RAG und Agenten auf!
:::

---

## Selbsttest und Übungen

*Stufe 1 bis 3: Verständnis, Anwendung & Vertiefungs-Challenge*

#### Stufe 1: Verständnisfragen (ohne Code beantwortbar)

1. Ein Projektteam trainiert für die Vorhersage von Studienabbrüchen an einer Hochschule mit 14 tabellarischen Verwaltungsmerkmalen ein tiefes neuronales Netz mit fünf verdeckten Schichten (Test-ROC-AUC = 0,81) und möchte dessen Entscheidungen anschließend mit LIME erklären. Welchen methodischen Einwand erhebt **Cynthia Rudin (2019)** [@rudin2019stop] gegen dieses Vorgehen, und welchen konkreten ersten Schritt sollten Sie statt dessen durchführen?
2. Erklären Sie präzise: Warum gibt die eingebaute **Gini-Feature-Importance** eines ungebremsten Random Forests einer völlig zufälligen sechsstelligen Antragsnummer oft ein hohes Gewicht (8,0 %), während **Permutation Feature Importance** auf den Testdaten nur einen minimalen Qualitätsverlust mißt (ca. 0,011 AUC-Punkte bzw. 3,9 % Restrauschen auf 250 Fällen), und warum darf man das Modell beim Berechnen der Permutation Importance **nicht** neu trainieren [@breiman2001randomforest; @fisher2019mcr]?
3. Ihr Kollege schreibt in die Zusammenfassung einer SHAP-Analyse: *„Der SHAP-Beeswarm beweist, daß eine längere Kreditlaufzeit kausal zu mehr Zahlungsausfällen führt; wenn wir allen Kunden maximal 12 Monate Laufzeit erlauben, halbieren wir unsere Ausfälle.“* Erklären Sie, welcher Fehlschluß hier vorliegt, und formulieren Sie den Befund fachlich korrekt um.

#### Stufe 2: Anwendungs- und Interpretationsaufgaben (mit Rechen- & Notebook-Bezug)

4. Berechnen Sie von Hand die beiden **SHAP-Werte** $\phi_{\text{M1}}$ und $\phi_{\text{M2}}$ in einem vereinfachten Zwei-Merkmale-Kreditmodell (M1 = Girokonto im Plus, M2 = Bürge vorhanden): Ohne Information beträgt die Bewilligungschance $v(\emptyset) = 50\,\%$; mit M1 allein $v(\{\text{M1}\}) = 70\,\%$; mit M2 allein $v(\{\text{M2}\}) = 66\,\%$; mit beiden zusammen $v(\{\text{M1}, \text{M2}\}) = 90\,\%$. Prüfen Sie anschließend die lokale Summengarantie $\phi_0 + \phi_{\text{M1}} + \phi_{\text{M2}} = v(\{\text{M1}, \text{M2}\})$!
5. Öffnen Sie das Übungs-Notebook [`09_xai_gradcam_shap_fairness.ipynb`](/notebooks/exercises/09_xai_gradcam_shap_fairness.ipynb): Implementieren Sie in Aufgabe 1 die zwei fehlenden Zeilen der PyTorch-Funktion `compute_gradcam` (`alpha` als Mittelwert der Gradienten über Höhe und Breite sowie die `ReLU`-gewichtete Summe der Feature Maps) und vergleichen Sie die Heatmap einer infizierten Blutzelle zwischen eingefrorenem Phase-1- und feinangepaßtem Phase-2-`MobileNetV2` (sowie im interaktiven **Vision-XAI-Explorer** gegen `CompactMalariaCNN` und `ViT-Tiny`).

#### Stufe 3: Vertiefungs-Challenge (Fairness & EU AI Act)

6. Ordnen Sie die folgenden vier geplanten Systeme begründet in die **vier Risikostufen des EU AI Act** [@eu2024aiact; @eu2026omnibus] ein und nennen Sie die jeweils zentrale Rechtsfolge: **(a)** eine Software, die per Webcam in einer Hochschul-Vorlesung laufend Müdigkeit und Langeweile einzelner Studierender erkennt; **(b)** ein System, das Bewerbungen für ein Trainee-Programm automatisch vorsortiert; **(c)** ein Kundenservice-Chatbot auf einer Webseite; **(d)** ein ML-Modell, das den täglichen Brötchenbedarf einer Bäckereikette prognostiziert. Prüfen Sie außerdem im interaktiven **Fairness-Explorer**, welche Risikoschwelle $\tau_{\text{Jung}}$ für Berufseinsteiger im `UCI German Credit`-Testset die Fehlablehnungsrate (FPR) an Etablierte ($\tau_{\text{Etabliert}} = 0{,}50$) angleicht und was dabei mit Kalibrierung (PPV) und Ausfall-Erkennung (TPR) geschieht!

:::vertiefung{title="Lösungshinweise zum Selbsttest (alle 6 Aufgaben)"}
- **Zu 1 (Rudin-Check auf Tabellen):** Auf strukturierten Verwaltungs- und Wirtschaftstabellen mit wenigen fachlich klaren Merkmalen erreichen intrinsisch interpretierbare *Glass-Box*-Modelle (Logistische Regression, flacher Entscheidungsbaum, GAM / kurze Regellisten) oft praktisch denselben Test-AUC wie tiefe Netze, ohne daß eine nachträgliche, stichprobenabhängige LIME-Näherung zwischen Modell und Mensch geschaltet werden muß [@rudin2019stop]. Zudem berührt eine Studienabbruch-Prognose mit Interventionsfolgen den Bildungsbereich (**Hochrisiko nach EU AI Act Anhang III Nr. 3**). **Konkreter erster Schritt:** Trainieren Sie auf exakt demselben Train/Test-Split eine sauber aufbereitete **Logistische Regression** (sowie einen flachen Baum der Tiefe 3); erreicht die Glass-Box z. B. AUC = 0,80 gegenüber 0,81, ist das direkt einsehbare Modell vorzuziehen.
- **Zu 2 (Gini-Falle vs. Permutation Importance ohne Neutraining):** Gini-Importance summiert die Unreinheits-Reduktion auf den **Trainingsdaten**; eine sechsstellige Zufallsnummer bietet an jedem tiefen Knoten tausende mögliche Schwellenwerte, mit denen ungebremste Bäume Zufallsrauschen auswendig lernen (**High-Cardinality- & Overfitting-Bias**). **Permutation Importance** vertauscht die Spalte dagegen auf den **ungesehenen Testdaten**: Da die Zufallszahl keinen echten Zusammenhang zum Zielwert neuer Fälle besitzt, bleibt der Test-AUC beim Mischen nahezu unverändert (0,011 AUC-Punkte Stichprobenrauschen bzw. 3,9 % relativer Anteil gegenüber 0,152 AUC-Verlust / 56,9 % beim Girokonto-Saldo). **Warum kein Neutraining?** Wir prüfen die Abhängigkeit des *bereits bestehenden, eingefrorenen* Modells. Würde man nach dem Mischen neu trainieren, würde ein neues Modell auf korrelierte Nachbarspalten ausweichen, der Testfehler bliebe klein, und man würde fälschlich schließen, das ursprüngliche Modell habe die Spalte kaum genutzt.
- **Zu 3 (SHAP $\neq$ Kausalität):** SHAP mißt ausschließlich, wie stark ein Merkmal die Vorhersageformel *dieses konkreten Modells* auf Basis historischer Korrelationen verschiebt, beweist aber keine kausale Interventionswirkung (**Confounding**: Kunden mit knappem Budget oder hoher Kreditsumme wählen von sich aus längere Laufzeiten). Würde die Bank alle Kunden pauschal auf maximal 12 Monate Laufzeit zwingen, verdreifachte sich bei einem 36-Monats-Kredit die monatliche Tilgungsrate, was die reale Zahlungsunfähigkeit sogar drastisch erhöhen könnte! **Korrekte Formulierung:** *„Für das vorliegende Gradient-Boosting-Modell geht eine längere beantragte Kreditlaufzeit im historischen Datenbestand im Mittel mit einer höheren geschätzten Ausfallwahrscheinlichkeit ($\text{mean}(|\text{SHAP}|) = 6{,}0$ %-Punkte) einher.“*
- **Zu 4 (Handrechnung der Shapley-Werte für M1 und M2):** Basiswert $\phi_0 = v(\emptyset) = 50\,\%$. Es gibt $2! = 2$ Reihenfolgen:
  1. Reihenfolge *(erst M1, dann M2)*: M1 bringt $v(\{\text{M1}\}) - v(\emptyset) = 70 - 50 = +20\,\%$; M2 bringt beim Hinzukommen $v(\{\text{M1}, \text{M2}\}) - v(\{\text{M1}\}) = 90 - 70 = +20\,\%$.
  2. Reihenfolge *(erst M2, dann M1)*: M2 bringt $v(\{\text{M2}\}) - v(\emptyset) = 66 - 50 = +16\,\%$; M1 bringt beim Hinzukommen $v(\{\text{M1}, \text{M2}\}) - v(\{\text{M2}\}) = 90 - 66 = +24\,\%$.
  - **Ergebnis (Durchschnitt über beide Reihenfolgen):** $\phi_{\text{M1}} = \frac{20 + 24}{2} = \mathbf{+22\,\%}$ und $\phi_{\text{M2}} = \frac{20 + 16}{2} = \mathbf{+18\,\%}$ (die gemeinsame Synergie von $+4\,\%$ wird exakt je zur Hälfte aufgeteilt).
  - **Summenprobe:** $\phi_0 + \phi_{\text{M1}} + \phi_{\text{M2}} = 50\,\% + 22\,\% + 18\,\% = \mathbf{90\,\%} = v(\{\text{M1}, \text{M2}\})$ (exakt erfüllt!).
- **Zu 5 (PyTorch Grad-CAM im Notebook):** Die beiden Zeilen lauten `alpha = G.mean(dim=(1, 2))` (Kanalgewicht durch Mittelung über das 7 × 7-Ortsraster) und `cam = F.relu((alpha[:, None, None] * A).sum(dim=0))` (bzw. als explizite `for`-Schleife über alle Kanäle `k` gefolgt von `F.relu`). Im Vergleich bündelt das feinangepaßte Phase-2-Modell den Fokus präzise auf dem violetten *Plasmodium*-Einschluß (96,1 % Fokus gegenüber 76,2 % im eingefrorenen Phase-1-Modell; vollständiger Code in [`09_xai_gradcam_shap_fairness_loesung.ipynb`](/notebooks/solutions/09_xai_gradcam_shap_fairness_loesung.ipynb)).
- **Zu 6 (EU AI Act Einstufung & Fairness-Explorer):**
  - **(a) Webcam-Müdigkeits-/Emotionserkennung in der Vorlesung:** **Stufe 1: Unannehmbares Risiko (Verboten nach Art. 5 Abs. 1 lit. f EU AI Act, seit 2. Februar 2025)**, da Emotionserkennung in Bildungseinrichtungen und am Arbeitsplatz außerhalb rein medizinischer oder sicherheitstechnischer Zwecke untersagt ist.
  - **(b) Automatische Bewerbungsvorauswahl für Trainees:** **Stufe 2: Hohes Risiko (Anhang III Nr. 4a: Beschäftigung & Personalauswahl; zusätzlich DSGVO Art. 22)** $\rightarrow$ strenge Auflagen nach Art. 9 bis 15 sowie Bias-Prüfung mit Schutzauflagen nach Art. 4a (verbindlicher AI-Act-Stichtag nach VO 2026/1744: 2. Dezember 2027, während **DSGVO Art. 22** rein vollautomatische Ablehnungen bereits heute unmittelbar untersagt).
  - **(c) Kundenservice-Chatbot:** **Stufe 3: Transparenzrisiko (Art. 50 Abs. 1, seit 2. August 2026)** $\rightarrow$ klare Offenlegungspflicht gegenüber Nutzern, daß sie mit einem KI-System kommunizieren.
  - **(d) Brötchenbedarfs-Prognose ohne Personenbezug:** **Stufe 4: Minimales Risiko** $\rightarrow$ frei von besonderen AI-Act-Zulassungspflichten.
  - **Fairness-Explorer (250er-Testset):** Beim Modell **mit Alter** gleicht erst eine Anhebung auf **$\tau_{\text{Jung}} \approx 0{,}74$** (bei $\tau_{\text{Etabliert}} = 0{,}50$) die Fehlablehnung guter Zahler an (FPR 7,4 % vs. 5,4 %, Differenz 2,0 %-Punkte), doch bleibt eine PPV-Lücke von 5,7 %-Punkten (66,7 % vs. 72,4 %) und die Ausfall-Erkennung (TPR) bricht bei jungen Antragstellern auf 20,0 % (vs. 38,2 %) ein! Im Modell **ohne Alter** gleicht $\tau_{\text{Jung}} \approx 0{,}65$ die FPR auf 7,4 % vs. 8,8 % an (bei $\tau_{\text{Jung}} = 0{,}67$: FPR 3,7 % vs. 8,8 %, PPV springt auf 80,0 % vs. 67,5 %), was das Unmöglichkeitstheorem anschaulich bestätigt!
:::

---

## Literatur und weitere Links

*Stufe 2/3: Verifizierte Primärquellen, Standardwerke & interaktive Ressourcen*

### Literaturverzeichnis

<!-- bibliography -->

### Kommentierte Leseempfehlungen

- **Christoph Molnar (2025):** *Interpretable Machine Learning: A Guide for Making Black Box Models Explainable* (3. Aufl.) [@molnar2025iml] · [Kostenfreie Online-Vollversion (`christophm.github.io/interpretable-ml-book`)](https://christophm.github.io/interpretable-ml-book/). Das klarste, durchgehend frei im Browser lesbare Standardwerk zu Glass-Box-Modellen, Permutation Importance, LIME, SHAP und kontrafaktischen Erklärungen.
- **Cynthia Rudin (2019):** *Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead*, Nature Machine Intelligence 1(5), 206–215 [@rudin2019stop] · [Verlagslink (DOI: `10.1038/s42256-019-0048-x`)](https://doi.org/10.1038/s42256-019-0048-x) · [Kostenfreier Open-Access-Volltext auf arXiv (`1811.10154`)](https://arxiv.org/abs/1811.10154). Pointierter Grundsatzartikel, warum auf strukturierten Hochrisiko-Tabellen stets zuerst ein transparentes Modell geprüft werden muß.
- **Scott M. Lundberg & Su-In Lee (2017)** [@lundberg2017shap] ([NeurIPS-Volltext auf arXiv](https://arxiv.org/abs/1705.07874)), **Scott M. Lundberg et al. (2020)** [@lundberg2020treeshap] (*Nature Machine Intelligence*, `TreeSHAP`), **Lloyd S. Shapley (1953)** [@shapley1953value] und **Erik Štrumbelj & Igor Kononenko (2014)** [@strumbelj2014shapley]. Die vier Schlüsselpublikationen hinter **SHAP** und **`TreeSHAP`**.
- **Marco Tulio Ribeiro, Sameer Singh & Carlos Guestrin (2016):** *„Why Should I Trust You?“: Explaining the Predictions of Any Classifier* [@ribeiro2016lime] · [Freier Volltext auf arXiv (`1602.04938`)](https://arxiv.org/abs/1602.04938). Die Originalarbeit zu **LIME** inklusive des Wolf-vs.-Husky-Schnee-Experiments.
- **Ramprasaath R. Selvaraju et al. (2017):** *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization* [@selvaraju2017gradcam] ([arXiv-Volltext](https://arxiv.org/abs/1610.02391)) sowie **Julius Adebayo et al. (2018):** *Sanity Checks for Saliency Maps* [@adebayo2018sanity] ([arXiv-Volltext](https://arxiv.org/abs/1810.03292)) und **Sebastian Lapuschkin et al. (2019):** *Unmasking Clever Hans predictors* [@lapuschkin2019cleverhans] ([Open Access bei Nature Communications](https://doi.org/10.1038/s41467-019-08987-4)). Das methodische Fundament für belastbares visuelles Debugging tiefer Netze.
- **Solon Barocas, Moritz Hardt & Arvind Narayanan (2023):** *Fairness and Machine Learning: Limitations and Opportunities* (MIT Press) [@barocas2023fairml] · [Kostenfreie Online-Vollversion (`fairmlbook.org`)](https://fairmlbook.org/), zusammen mit **Alexandra Chouldechova (2017)** [@chouldechova2017fair] ([arXiv-Volltext](https://arxiv.org/abs/1703.00056)) und **Jon Kleinberg, Sendhil Mullainathan & Manish Raghavan (2017)** [@kleinberg2017tradeoffs] ([arXiv-Volltext](https://arxiv.org/abs/1609.05807)). Die maßgeblichen Referenzen zu Bias-Quellen, Proxy-Variablen und dem mathematischen Unmöglichkeitstheorem.
- **Europäisches Parlament & Rat (2024 / 2026 / 2016):** *KI-Verordnung (EU) 2024/1689 (EU AI Act)* [@eu2024aiact] ([Offizieller Volltext auf EUR-Lex](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)), *Änderungsverordnung (EU) 2026/1744 (Digital Omnibus on AI)* [@eu2026omnibus] ([EUR-Lex](https://eur-lex.europa.eu/eli/reg/2026/1744/oj)) und *DSGVO (EU) 2016/679 (insb. Art. 22)* [@eu2016gdpr] ([EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj)).

### Interaktive Browser-Werkzeuge & Dokumentationen

- **Google PAIR Explorables (Measuring Fairness):** [pair.withgoogle.com/explorables/measuring-fairness](https://pair.withgoogle.com/explorables/measuring-fairness/) (anschauliche interaktive Browser-Simulation zu Konfusionsmatrizen und konkurrierenden Fairness-Maßen).
- **Offizielle SHAP-Dokumentation & Galerie:** [shap.readthedocs.io](https://shap.readthedocs.io/) (Python-Referenz für `TreeExplainer`, Waterfall-, Beeswarm- und Text-/Bild-Erklärungen).
