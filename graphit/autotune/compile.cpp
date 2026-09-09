#include <graphit/frontend/high_level_schedule.h>
namespace graphit {
void user_defined_schedule (graphit::fir::high_level_schedule::ProgramScheduleNode::Ptr program) {
    program->configApplyDirection("s1", "SparsePush");
    program->configApplyParallelization("s1", "dynamic-vertex-parallel");
    program->configApplyPriorityUpdateDelta("s1", 516305 );
    program->configApplyPriorityUpdate("s1", "eager_priority_update" );}
}