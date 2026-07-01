import os
import shutil
import json
import wave
import sys
import torch
import gc
import concurrent.futures
import threading
import logging
import jiwer
import re

# ==========================================
# SILENCE ANNOYING LIBRARY DEBUG LOGS
# ==========================================
logging.getLogger("piper").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("fsspec").setLevel(logging.WARNING)
logging.getLogger("filelock").setLevel(logging.WARNING)
logging.getLogger("faster_whisper").setLevel(logging.WARNING)

# ==========================================
# PYTORCH 2.6 SECURITY BYPASS
# ==========================================
_original_load = torch.load
def _legacy_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _original_load(*args, **kwargs)
torch.load = _legacy_load

import utmos
from piper import PiperVoice
from faster_whisper import WhisperModel

# ==========================================
# 1. BATCH SETUP & LIMITS
# ==========================================
# We define the list of datasets to process (skipping 010)
DATASETS_TO_PROCESS = ["004", "006", "016", "017", "018", "019", "020", "031"]

MAX_WORKERS = 16 
PHASE2_WORKERS = 8 
TOP_PERCENTILE = 0.05 

print_lock = threading.Lock()
inference_lock = threading.Lock()

# ==========================================
# 2. DEFINE DYNAMIC RANGES & TEXTS
# ==========================================
def get_range(start, end, step):
    vals = []
    curr = start
    while curr <= end + (step / 2):
        vals.append(round(curr, 3))
        curr += step
    return vals

TEST_NOISE_SCALES = get_range(0.1, 1.0, 0.05)
TEST_NOISE_WS = get_range(0.1, 1.0, 0.05)
TEST_LENGTH_SCALES = [0.85, 1.0, 1.15]

TEST_TEXTS = [
    "Foaia aurie a copacului bătrân foșnea aievea în tăcerea uluitoare a pădurii.",
    "Gheorghe a cerut cinci chifle calde și niște gem dulce pentru micul dejun.",
    "Zmeul zdruncinat a tresărit brusc, spărgând geamul prăfuit cu o gheară ascuțită.",
    "Câinele țăranului mușcă pâinea caldă, în timp ce mâța se furișează afară.",
    "Un vultur stă pe un pisc falnic, ținând un pix albastru în plisc.",
    "Ploaia măruntă și rece a înghețat noroiul de pe ulița satului părăsit.",
    "Vrăjitorul bătrân a așezat cu grijă ceaunul fierbinte pe vatra plină de cenușă.",
    "Un unchi morocănos a înghițit în grabă o bucată de gheață din greșeală.",
    "Lumina lunii mângâia blând crengile aplecate ale sălciilor plângătoare de pe malul râului.",
    "Rățușca cea mofturoasă a ronțăit repede câteva boabe proaspete de porumb galben.",
    "Vânătorul cel neînfricat a pândit lupul flămând până la lăsarea întunericului adânc.",
    "Șoferul grăbit a claxonat lung, depășind o căruță greoaie încărcată cu fân uscat.",
    "Ciobanul își fluieră câinii, adunând turma de oi de pe pajiștea înverzită.",
    "Amintirea acelei dimineți cețoase a rămas întipărită adânc în sufletul călătorului străin.",
    "Băiatul pistruiat a aruncat o pietricică rotundă, tulburând oglinda liniștită a lacului.",
    "Peștele argintiu a sărit curajos din apa tulbure a pârâului rece.",
    "Bunicul își caută ochelarii rătăciți pe polița prăfuită din bucătărie.",
    "Căprioara speriată s-a ascuns iute în desișul întunecat al codrului.",
    "Fata moșului torcea lână aspră lângă soba încinsă din odaie.",
    "Gândacul verde s-a cățărat încet pe frunza lată de brusture.",
    "Ușa scârțâitoare a vechiului hambar s-a trântit brusc în bătaia vântului.",
    "Zidăria turnului dărăpănat a fost năpădită de iederă sălbatică și mușchi.",
    "Cizmarul cel harnic a bătut un cui îndoit în talpa ghetei roase.",
    "O ghindă coaptă a căzut bufniind pe acoperișul de șindrilă al cabanei.",
    "Măicuța a frământat aluatul pufos pentru cozonacii cu nucă și stafide.",
    "Șarpele șiret s-a strecurat furiș sub piatra încălzită de razele soarelui.",
    "Păunul mândru și-a rotat coada strălucitoare în curtea boierească.",
    "Cireșele pietroase din livada bunicilor au un gust dulce-acrișor inconfundabil.",
    "Călărețul ostenit a tras frâiele calului neastâmpărat la marginea prăpastiei.",
    "Ciocănitoarea a tocat mărunt scoarța groasă a stejarului uscat.",
    "Țânțarul sâcâitor i-a tulburat somnul liniștit al copilei obosite.",
    "Geamantanul greu a alunecat zgomotos pe treptele înguste de lemn.",
    "Fierarul satului a bătut potcoava roșie pe nicovala uriașă și neagră.",
    "O bufniță înțeleaptă a clipit somnoroasă din scorbura ferită de ploaie.",
    "Bătrâna a cules câteva crenguțe de mușețel pentru un ceai tămăduitor.",
    "Jderul agil a înșfăcat prada și s-a făcut nevăzut în hățișul pădurii.",
    "Măturătorul a strâns frunzele ruginii într-o grămadă mare la colțul străzii.",
    "Vâslașul a tăiat apa învolburată cu mișcări precise și pline de forță.",
    "Puiul de gâscă a ciugulit o fărâmă de pâine de pe poteca bătătorită.",
    "Muntele acoperit de nea strălucea feeric sub cerul senin de iarnă."
]

def clean_text(t):
    t = t.lower()
    t = re.sub(r'[^\w\s]', '', t)
    t = re.sub(r'\s+', ' ', t)
    return t.strip()

combinations = [(ns, ls, nw) for ns in TEST_NOISE_SCALES for ls in TEST_LENGTH_SCALES for nw in TEST_NOISE_WS]
total_combos = len(combinations)

# ==========================================
# MASTER LOOP: ITERATE THROUGH DATASETS
# ==========================================
for DATASET_NUM in DATASETS_TO_PROCESS:
    print(f"\n\n{'='*80}")
    print(f"🚀 INITIATING PIPELINE FOR DATASET: {DATASET_NUM}")
    print(f"{'='*80}")
    
    # ------------------------------------------
    # A. Dynamic Variable Setup
    # ------------------------------------------
    BASE_DIR = f"{DATASET_NUM}_dataset"
    
    # Handle the step count anomaly for 006
    step_count = "8388" if DATASET_NUM == "006" else "8500"
    MODEL_PATH = os.path.join(BASE_DIR, f"model_{DATASET_NUM}_{step_count}.onnx")
    
    ORIGINAL_JSON_PATH = f"{MODEL_PATH}.json"
    EVAL_DIR = os.path.join(BASE_DIR, "evaluation_audios")
    LOG_FILE = os.path.join(BASE_DIR, "evaluation_results.txt")
    TRANSCRIPT_LOG = os.path.join(BASE_DIR, "eval_transcriptions.txt")
    TEMP_DIR = os.path.join(BASE_DIR, "temp_configs")

    # Reset the kill switch for this dataset
    shutdown_flag = threading.Event()

    # ------------------------------------------
    # B. Directory Preparation
    # ------------------------------------------
    if os.path.exists(EVAL_DIR):
        shutil.rmtree(EVAL_DIR)
    os.makedirs(EVAL_DIR)

    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    os.makedirs(TEMP_DIR)

    print(f"Loading UTMOS model (Naturalness Judge) for Dataset {DATASET_NUM}...")
    judge_utmos = utmos.Score()

    # ------------------------------------------
    # C. PHASE 1 (Worker Function)
    # ------------------------------------------
    def phase1_generate_and_score(combo_idx, ns, ls, nw):
        if shutdown_flag.is_set():
            return None

        temp_json_path = os.path.join(TEMP_DIR, f"temp_config_{combo_idx}.json")
        
        with open(ORIGINAL_JSON_PATH, 'r', encoding='utf-8') as f:
            config = json.load(f)
            
        config["inference"]["noise_scale"] = float(ns)
        config["inference"]["length_scale"] = float(ls)
        config["inference"]["noise_w"] = float(nw)
        
        with open(temp_json_path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2)

        generated_files = []
        
        try:
            voice = PiperVoice.load(MODEL_PATH, config_path=temp_json_path)
            total_utmos = 0.0
            
            for i, text in enumerate(TEST_TEXTS):
                if shutdown_flag.is_set():
                    return None

                audio_filename = f"cfg{combo_idx}_ns{ns:.2f}_ls{ls:.2f}_nw{nw:.2f}_text{i+1}.wav"
                audio_path = os.path.join(EVAL_DIR, audio_filename)
                
                with wave.open(audio_path, "wb") as wav_file:
                    wav_file.setnchannels(1)
                    wav_file.setsampwidth(2)
                    wav_file.setframerate(voice.config.sample_rate)
                    for chunk in voice.synthesize(text):
                        wav_file.writeframes(chunk.audio_int16_bytes)
                
                generated_files.append(audio_path)
                
                with inference_lock:
                    score = judge_utmos.calculate_wav_file(audio_path)
                total_utmos += score
                
            mean_utmos = total_utmos / len(TEST_TEXTS)
            
            with print_lock:
                print(f"⚡ Phase 1 [{DATASET_NUM}]: Generated Config {combo_idx}/{total_combos} | UTMOS: {mean_utmos:.3f}")
                
            return {
                "combo_idx": combo_idx,
                "noise_scale": ns,
                "length_scale": ls,
                "noise_w": nw,
                "mean_utmos": mean_utmos,
                "files": generated_files,
                "transcription_logs": [] 
            }

        finally:
            if os.path.exists(temp_json_path):
                os.remove(temp_json_path)
            if 'voice' in locals():
                del voice

    # Execute Phase 1
    phase1_results = []
    try:
        print("\n" + "-"*50)
        print(f"🚀 PHASE 1: GENERATION & SCORING ({DATASET_NUM})")
        print("-"*50)
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = []
            for idx, (ns, ls, nw) in enumerate(combinations, 1):
                futures.append(executor.submit(phase1_generate_and_score, idx, ns, ls, nw))
                
            for future in concurrent.futures.as_completed(futures):
                res = future.result()
                if res is not None:
                    phase1_results.append(res)

    except KeyboardInterrupt:
        print(f"\n\n⚠️ CRITICAL: Ctrl+C detected! Aborting Phase 1 for {DATASET_NUM}...")
        shutdown_flag.set()
        executor.shutdown(wait=False)
        sys.exit(0)

    # ------------------------------------------
    # D. CASCADE FILTER
    # ------------------------------------------
    phase1_results.sort(key=lambda x: x["mean_utmos"], reverse=True)
    keep_count = max(1, int(len(phase1_results) * TOP_PERCENTILE))
    phase2_candidates = phase1_results[:keep_count]

    print(f"\n⚠️ Dynamic Filter: Sending top {TOP_PERCENTILE*100}% ({keep_count} configs) to Phase 2.")

    # Free up memory to make room for Whisper
    del judge_utmos
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------
    # E. PHASE 2: PARALLEL WHISPER
    # ------------------------------------------
    print("\n" + "-"*50)
    print(f"🧠 PHASE 2: INTELLIGIBILITY SCORING ({DATASET_NUM})")
    print("-"*50)
    print(f"Loading Faster-Whisper 'large-v3' model ({PHASE2_WORKERS} internal workers)...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if torch.cuda.is_available() else "int8"
    judge_whisper = WhisperModel("large-v3", device=device, compute_type=compute_type, num_workers=PHASE2_WORKERS)

    def phase2_transcribe_and_score(item, idx, total_cands):
        if shutdown_flag.is_set():
            return None
            
        with print_lock:
            print(f"🔎 [{DATASET_NUM}] Transcribing Candidate {idx}/{total_cands} (Config {item['combo_idx']})...")
            
        total_wer = 0.0
        total_cer = 0.0
        
        for i, audio_path in enumerate(item["files"]):
            if shutdown_flag.is_set():
                return None

            reference_text = clean_text(TEST_TEXTS[i])
            
            segments, _ = judge_whisper.transcribe(audio_path, language="ro", beam_size=5)
            transcription = " ".join([segment.text for segment in segments])
            hypothesis_text = clean_text(transcription)
            
            wer = min(jiwer.wer(reference_text, hypothesis_text), 1.0)
            cer = min(jiwer.cer(reference_text, hypothesis_text), 1.0)
            
            total_wer += wer
            total_cer += cer
            
            item["transcription_logs"].append({
                "ref": reference_text,
                "hyp": hypothesis_text,
                "wer": wer,
                "cer": cer
            })
            
        mean_wer = total_wer / len(item["files"])
        mean_cer = total_cer / len(item["files"])
        
        mean_error = (mean_wer * 0.5) + (mean_cer * 0.5)
        intelligibility_score = (1.0 - mean_error) * 5.0
        master_score = (item["mean_utmos"] * 0.5) + (intelligibility_score * 0.5)
        
        item["mean_wer"] = mean_wer
        item["mean_cer"] = mean_cer
        item["master_score"] = master_score
        return item

    final_leaderboard = []

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=PHASE2_WORKERS) as executor:
            futures = []
            for idx, item in enumerate(phase2_candidates, 1):
                futures.append(executor.submit(phase2_transcribe_and_score, item, idx, len(phase2_candidates)))
                
            for future in concurrent.futures.as_completed(futures):
                res = future.result()
                if res is not None:
                    final_leaderboard.append(res)

    except KeyboardInterrupt:
        print(f"\n\n⚠️ CRITICAL: Ctrl+C detected! Aborting Phase 2 for {DATASET_NUM}...")
        shutdown_flag.set()
        executor.shutdown(wait=False)
        sys.exit(0)

    # ------------------------------------------
    # F. LOGGING & EXPORT FOR THIS DATASET
    # ------------------------------------------
    final_leaderboard.sort(key=lambda x: x["master_score"], reverse=True)

    with open(LOG_FILE, "w", encoding="utf-8") as log:
        log.write(f"🏆 HYPERPARAMETER SWEEP RESULTS ({DATASET_NUM}) 🏆\n")
        log.write(f"(Filtered dynamically to top {TOP_PERCENTILE*100}% of UTMOS before WER scoring)\n")
        log.write("="*80 + "\n\n")
        
        for rank, res in enumerate(final_leaderboard):
            ns = res["noise_scale"]
            ls = res["length_scale"]
            nw = res["noise_w"]
            utmos_val = res["mean_utmos"]
            wer_val = res["mean_wer"]
            cer_val = res["mean_cer"]
            master = res["master_score"]
            
            line = f"Rank {rank+1}: MASTER = {master:.3f} | UTMOS: {utmos_val:.2f} | WER/CER: {wer_val*100:.1f}%/{cer_val*100:.1f}% || ns={ns:.2f}, ls={ls:.2f}, nw={nw:.2f}"
            log.write(line + "\n")

    with open(TRANSCRIPT_LOG, "w", encoding="utf-8") as t_log:
        t_log.write(f"🔍 TRANSCRIPTION DIAGNOSTICS LOG ({DATASET_NUM}) 🔍\n")
        t_log.write("="*80 + "\n\n")
        
        for rank, res in enumerate(final_leaderboard):
            t_log.write(f"--- RANK {rank+1} (Config {res['combo_idx']}) ---\n")
            t_log.write(f"Parameters: ns={res['noise_scale']:.2f}, ls={res['length_scale']:.2f}, nw={res['noise_w']:.2f}\n")
            
            for i, log_item in enumerate(res["transcription_logs"]):
                t_log.write(f"\nSentence {i+1} [WER: {log_item['wer']*100:.0f}% | CER: {log_item['cer']*100:.0f}%]:\n")
                t_log.write(f"  REF: {log_item['ref']}\n")
                t_log.write(f"  HYP: {log_item['hyp']}\n")
            t_log.write("\n" + "="*80 + "\n\n")

    print(f"\n✅ Leaderboard saved to {LOG_FILE}")
    print(f"✅ Diagnostic transcriptions saved to {TRANSCRIPT_LOG}")

    # ------------------------------------------
    # G. APPLY CONFIG & CLEAN MEMORY FOR NEXT LOOP
    # ------------------------------------------
    if len(final_leaderboard) > 0:
        best_config = final_leaderboard[0]
        print(f"Applying best configuration (Rank 1) to {ORIGINAL_JSON_PATH}...")

        with open(ORIGINAL_JSON_PATH, 'r', encoding='utf-8') as f:
            final_config = json.load(f)

        final_config["inference"]["noise_scale"] = float(best_config["noise_scale"])
        final_config["inference"]["length_scale"] = float(best_config["length_scale"])
        final_config["inference"]["noise_w"] = float(best_config["noise_w"])

        with open(ORIGINAL_JSON_PATH, 'w', encoding='utf-8') as f:
            json.dump(final_config, f, indent=2)

        print(f"🎉 Dataset {DATASET_NUM} Complete! Parameters saved.")
        
        if os.path.exists(TEMP_DIR):
            shutil.rmtree(TEMP_DIR)

    # CRITICAL: Completely delete Whisper from GPU/CPU memory before loading 
    # UTMOS for the next dataset in the loop.
    del judge_whisper
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

print("\n" + "="*80)
print("🏁 ALL DATASETS PROCESSED SUCCESSFULLY! 🏁")
print("="*80)
