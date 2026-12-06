# Proyecto Final Integrador — Análisis y Exploración de Datos (INC-2505)

**Estudiante:** Saúl Alexis Alonso Soza (No. de Control: 23680024)  
**Docente:** Arístides Caballero Alfaro  
**Institución:** Tecnológico Nacional de México — Instituto Tecnológico de Cuautla  

## Descripción
Aplicación interactiva en **Streamlit** y **DuckDB** que integra las Unidades 1 a 6 de **INC-2505** sobre el caso de retención, ingresos y segmentación de clientes de la plataforma SaaS *NubeGestión MX*, incluyendo protocolo de privacidad de datos, estadística descriptiva y Regla de Tukey, limpieza (imputación por mediana, winsorización, transformación logarítmica, Min-Max y Z-Score), análisis inferencial (prueba *t*, IC 95% y regresión lineal/Pearson), agrupamiento **K-Means** con **Coeficiente de Silueta** y comunicación ejecutiva (*Data Storytelling*).

## Ejecución local
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Despliegue en Render
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
