# DEMO_PATH_ROOT="/media/user/萤捷YINGJIE/colosseum_raw/test"
DEMO_PATH_ROOT="../data/colosseum/test"  # PATH_TO_COLOSSEUM_DATASET
export test_episodes=25
export variation=$1  
export trial=0  
export epoch=last  
export model_folder="runs/tgmvla_test"  
export test_root_dir=model_folder

total_success_rate=0
task_count=0
success_rates=()

for root_task in \
    "basketball_in_hoop" \
    "close_box" \
    "empty_dishwasher" \
    "get_ice_from_fridge" \
    "hockey" \
    "meat_on_grill" \
    "move_hanger" \
    "wipe_desk" \
    "open_drawer" \
    "slide_block_to_target" \
    "reach_and_drag" \
    "put_money_in_safe" \
    "place_wine_at_rack_location" \
    "insert_onto_square_peg" \
    "turn_oven_on" \
    "straighten_rope" \
    "setup_chess" \
    "scoop_with_spatula" \
    "close_laptop_lid" \
    "stack_cups"; do
    
    echo ""
    echo "========================================"
    echo "Test task: $root_task"
    export DEMO_PATH=$DEMO_PATH_ROOT/$root_task
    export task_list=${root_task}_${variation}
    export test_dir=$test_root_dir/epoch_${epoch}_trial_${trial}/$variation/$root_task/  

    export DATA_PATH=$DEMO_PATH/$task_list/
    if [ ! -e "$DATA_PATH" ]; then
        echo "$DATA_PATH does not exist, skipping this iteration."
        continue
    fi    

    # echo $test_dir
    output=$(python tools/test_colosseum.py \
        --model-folder $model_folder \
        --eval-datafolder $DEMO_PATH \
        --tasks $task_list \
        --eval-episodes $test_episodes \
        --episode-length 25 \
        --log-name $test_dir \
        --device 1 \
        --model-name model_$epoch.pth \
        --headless 2>&1 | tee /dev/tty )
        # --save-video 
    
    success_rate=$(echo "$output" | grep -oP "Average success rate:\s*\K[0-9.]+" | head -1)

    if [ ! -z "$success_rate" ]; then
        echo "Success rate for $root_task: $success_rate%"
        total_success_rate=$(echo "$total_success_rate + $success_rate" | bc)
        task_count=$((task_count + 1))
        success_rates+=("$root_task: $success_rate%")
    else
        echo "Warning: Could not extract success rate for $root_task"
    fi
    echo ""
done

echo "========================================"
echo "SUMMARY"
echo "========================================"

if [ $task_count -gt 0 ]; then
    average_success_rate=$(echo "scale=2; $total_success_rate / $task_count" | bc)
    echo "Tested $task_count out of 20 tasks"
    echo "Average success rate across all tested tasks: $average_success_rate%"
else
    echo "Warning: No tasks were successfully tested."
fi


