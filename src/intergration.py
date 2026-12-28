import datetime
import math
from pathlib import Path
import pandas as pd
from Bio.Seq import Seq

G_FILE_EXPERIMENT_PROMOTER_FILE = Path(r'../data/training and validation data.xlsx')
G_FILE_LB_FPKM_FILE = Path(r'../data/transcriptome.xls')
G_FILE_PROMOTER = Path(r"../data/allPromoter.fa")
G_LIST_LEGAL_NUCLEOTIDE = ['A', 'T', 'C', 'G', 'N']
G_DIC_BASETAB = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}

def checkSeq(seq: str, legalBase = G_LIST_LEGAL_NUCLEOTIDE):
    for base in seq.upper():
        if base not in legalBase:
            print(f"[checkSeq] Warnning:: illegal base {base}")
            return False
    return True

def getCompleChain(dna: str):
    comDNA = ''
    for index in range(len(dna)):
        if dna[index] in G_DIC_BASETAB:
            comDNA += G_DIC_BASETAB[dna[index]]
        else:
            print(f"Warning:: unknow base {dna[index]}")
            comDNA += 'N'

    return comDNA[::-1]


def readFasta(seqFile):
    t_dicSequence = {}
    with open(seqFile) as file:
        t_strName = ''
        t_strSequence = ''
        for line in file:
            if line.startswith('>'):
                if 0 < len(t_strSequence):
                    t_dicSequence[t_strName] = t_strSequence.upper()
                if 0 < len(t_strName) and 0 == len(t_strSequence):
                    print(t_strName,'without sequence')
                t_strSequence = ''
                t_strName = line.rstrip().lstrip()
            else:
                t_strSequence += line.rstrip()
        if t_strName not in t_dicSequence:
            t_dicSequence[t_strName] = t_strSequence.upper()

    return t_dicSequence

def getExperimentPromoter(dataFile: Path = G_FILE_EXPERIMENT_PROMOTER_FILE, sheet_name: str = 'Sheet1'):
    data = pd.read_excel(dataFile, sheet_name=sheet_name)
    allPromoters = readFasta(G_FILE_PROMOTER)
    geneID = data['Gene_ID'].tolist()
    promoterID = []
    for item in geneID:
        if str(item).split('_'):
            continue
        if 2 == len(str(item).split('_')):
            promoterID.append(str(item).split('_')[1])
    allRecord = {}
    for item in promoterID:
        seqName = f"PP_RS{item:05d}_promoter"
        if seqName in allPromoters:
            proSeq = allPromoters[f"PP_RS{int(item):05d}_promoter"]
            allRecord[proSeq.upper()] = str(item)
            allRecord[getCompleChain(proSeq.upper().strip())] = str(item) + '_reverse'
        else:
            print(f"[getExperimentPromoter] The promoter {seqName} that was designed for the experiment was not found")

    return allRecord

def getLBTranscriptome(dataFile: Path = G_FILE_LB_FPKM_FILE, sheet_name: str = 'fpkm'):
    data = pd.read_excel(dataFile, sheet_name=sheet_name)
    promoterName = data['Gene_ID'].tolist()
    transcriptome = data['meanTranscriptome'].tolist()
    allRecord = {}
    for index in range(len(promoterName)):
        if not pd.isna(promoterName[index]) and not pd.isna(transcriptome[index]):
            name = promoterName[index].split('-')[1]
            allRecord[name] = transcriptome[index]
            allRecord[name+'_reverse'] = transcriptome[index]
    return allRecord

def getExperimentTranscriptome(dataFile: Path = G_FILE_EXPERIMENT_PROMOTER_FILE, sheet_name: str = 'Sheet1'):
    data = pd.read_excel(dataFile, sheet_name=sheet_name)
    allPromoters = readFasta(G_FILE_PROMOTER)
    geneID = data['Gene_ID'].tolist()
    promoterID = []
    for item in geneID:
        if str(item).split('_'):
            continue
        if 2 == len(str(item).split('_')):
            promoterID.append(str(item).split('_')[1])
    transcriptome = data['fpkm'].tolist()
    allRecord = {}
    for index in range(len(promoterID)):
        seqName = f"PP_RS{promoterID[index]:05d}_promoter"
        if seqName in allPromoters:
            proSeq = allPromoters[f"PP_RS{int(item):05d}_promoter"]
            allRecord[proSeq.upper()] = transcriptome[index]
            allRecord[getCompleChain(proSeq.upper().strip())] = transcriptome[index]
        else:
            print(f"[getExperimentTranscriptome] The promoter {seqName} that was designed for the experiment was not found")

    return allRecord


def mianDecodedModelPrediction(recodFolder: Path):
    files = recodFolder.glob('*.txt')
    promoters = readFasta(G_FILE_PROMOTER)
    promoters = {seq: name[1:-9] for name, seq in promoters.items()}
    promoters.update({str(Seq(seq).reverse_complement()): name + '_reverse' for seq, name in promoters.items()})
    experimentPromoters = getExperimentPromoter(dataFile=G_FILE_EXPERIMENT_PROMOTER_FILE)
    experimentTranscriptome = getExperimentTranscriptome(dataFile=G_FILE_EXPERIMENT_PROMOTER_FILE)
    LBTranscriptome = getLBTranscriptome(dataFile=G_FILE_LB_FPKM_FILE)
    for file in files:
        record = []
        record.append(['PromoterName', 'Promoter', 'sgRNA', 'PAM', 'OriginalPrediction',
                       '2DeltaDeltaCT', 'UP_DOWN'])
        with open(file) as f:
            print(f"Processing file: {file}")
            for line in f.readlines():
                t_promoter = line.strip().split('+')[0]
                temp = []
                if t_promoter in experimentPromoters:
                    temp.append(experimentPromoters[t_promoter])
                    temp.extend(line.strip().replace("\t", "+").split("+"))
                    log10DeltaCT = float(temp[-1]) - math.log10(1 + experimentTranscriptome[t_promoter])
                    DeltaCT = math.pow(10, log10DeltaCT)
                    temp.append(DeltaCT)
                    temp.append('UP' if DeltaCT > 0 else 'DOWN')
                if t_promoter in promoters:
                    temp.append(promoters[t_promoter])
                    temp.extend(line.strip().replace("\t", "+").split("+"))
                    if promoters[t_promoter] in LBTranscriptome:
                        t_transcriptome = LBTranscriptome[promoters[t_promoter]]
                    else:
                        t_transcriptome = 0
                        print(f"Can't find the transcriptome for promoter {promoters[t_promoter]}")
                    log10DeltaCT = float(temp[-1]) - math.log10(1 + t_transcriptome)
                    DeltaCT = math.pow(10, log10DeltaCT)
                    temp.append(DeltaCT)
                    temp.append('UP' if log10DeltaCT >= 0 else 'DOWN')
                else:
                    temp.append('Nan')
                    temp.extend(line.strip().replace("\t", "+").split("+"))
                    temp.extend([0, 'Nan'])
                    print(f"Can't find the promoter name in experiment dataset or "
                          f"all promoter dataset with sequence {t_promoter}")
                record.append(temp)
        pd.DataFrame(record).to_excel(file.with_suffix(".xlsx"), index=None, header=False)
        print(f"You can view the original prediction results of the model in file {file.with_suffix('.txt')} and the Fold Change results predicted by the model in file {file.with_suffix('.xlsx')}. ")

