# Detección de neumonía en radiografías de tórax con CNN

> 🇬🇧 English version below.

Clasificación de radiografías de tórax (normal / neumonía) con redes neuronales convolucionales en Keras. Práctica de la asignatura *Desafíos de la Programación* (Grado en Ingeniería Informática, Universidad de Alicante, 2025).

**Resultado final: AUC 0,9925 en validación cruzada estratificada de 10 pliegues. Mejora estadísticamente significativa frente a LeNet-5 (Wilcoxon, p = 0,0098).**

## Qué hice

1. **Metodología de validación.** Antes de entrenar ningún modelo comparé un *split* único 75/25 con un *stratified 10-fold CV*. El split único dio 2 de 10 ejecuciones con valores atípicos, así que todos los experimentos usan 10-fold con semilla fija para que las comparaciones sean justas.

   ![CV vs split](figures/01_cv_vs_split.png)

2. **Baseline LeNet-5** (32×32, escala de grises): AUC 0,9873 ± 0,0023 y F1 0,9658. Analicé los errores desde el punto de vista clínico: los 105 falsos negativos (enfermos enviados a casa) son el error más grave.

3. **Torneo de arquitecturas.** Probé cuatro variantes: BatchNorm + Dropout, red más profunda con `padding='same'`, doble convolución y `GlobalAveragePooling2D`.

   | Modelo | AUC medio | ± std | F1 | Falsos negativos |
   |---|---|---|---|---|
   | **Modelo 5 (GAP)** | **0,9894** | 0,0030 | 0,9695 | 150 |
   | Modelo 3 (profundo) | 0,9884 | 0,0026 | 0,9725 | 113 |
   | Modelo 4 (doble conv) | 0,9870 | 0,0029 | **0,9740** | **108** |
   | Base (LeNet-5) | 0,9865 | 0,0015 | 0,9643 | 152 |
   | Modelo 2 (BN + Dropout) | 0,9839 | 0,0061 | 0,9676 | 152 |

   ![Comparativa](figures/03_model_comparison.png)

4. **Test de Wilcoxon** sobre los AUC de los 10 pliegues: solo el Modelo 5 mejora a la baseline de forma significativa (p = 0,0137).

5. **Optimizadores:** Adam, RMSprop y AdamW. Con RMSprop el AUC pasa de 0,99 (0,9905), aunque tiene más falsos negativos.

6. **Data augmentation con criterio médico.** El volteo horizontal es anatómicamente plausible y el vertical no. La estrategia "realista" (micro-rotación, zoom y contraste) sube el AUC a **0,9925**.

   ![Matriz final](figures/06_final_confusion_augmented.png)

## Conclusiones

- El modelo final (GAP + RMSprop + augmentation) es significativamente mejor que la baseline (p = 0,0098).
- La mejora que aporta solo la augmentation no es significativa (p = 0,065): el rendimiento ya está cerca de saturarse.
- Para un uso clínico real convendría priorizar la sensibilidad (menos falsos negativos) frente al AUC global.

## Cómo ejecutarlo

El código está pensado para Google Colab con GPU.

```bash
pip install tensorflow scikit-learn scipy matplotlib seaborn pillow
```

Dataset: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia), de Kermany et al., con licencia CC BY 4.0. En la práctica se usó la versión reescalada a 512 px que da la asignatura.

`IA_log.md` recoge las consultas a IA (Gemini) que hice durante la práctica, tal como pedía el enunciado.

---

## 🇬🇧 English

Chest X-ray classification (normal vs. pneumonia) with Keras CNNs. Coursework for *Programming Challenges* (BSc Computer Engineering, University of Alicante, 2025).

**Final result: AUC 0.9925 under stratified 10-fold cross-validation, a statistically significant improvement over LeNet-5 (Wilcoxon, p = 0.0098).**

- Justified 10-fold stratified CV over a single split: the single split produced outliers in 2 out of 10 runs.
- Compared five architectures. Global Average Pooling gave the best AUC (0.9894). The double-convolution model had the fewest false negatives (108).
- Checked significance with Wilcoxon signed-rank tests, then tuned the optimizer (RMSprop: 0.9905).
- Used clinically plausible data augmentation (horizontal flip, micro-rotation, zoom, contrast), which raised the AUC to 0.9925.
- Discussed the clinical trade-off between AUC and sensitivity (false negatives).

Run it on Google Colab with a GPU. Dataset: Kermany et al., CC BY 4.0.
