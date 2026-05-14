#pragma once

#include <vector>
#include <string>

// Inizializza le matrici a zero (da chiamare all'inizio del main)
void initMetrics();

// Registra la verità (actual) e la predizione (predicted) per le specie (0-5)
void recordSpeciesResult(int actual, int predicted);

// Registra la verità (actual) e la predizione (predicted) per la salute (0-1)
void recordHealthResult(int actual, int predicted);

// Calcola e stampa a video Matrice di Confusione, Precision, Recall e F1-Score
void printPerformanceReport();
