// Every public header must compile on its own (with our warning flags).
#include "edge_inspect/backend.hpp"
#include "edge_inspect/backend_factory.hpp"
#include "edge_inspect/bounded_queue.hpp"
#include "edge_inspect/class_names.hpp"
#include "edge_inspect/detector.hpp"
#include "edge_inspect/letterbox.hpp"
#include "edge_inspect/pipeline.hpp"
#include "edge_inspect/postprocess.hpp"
#include "edge_inspect/version.hpp"

#include <gtest/gtest.h>

TEST(Headers, Compile) { SUCCEED(); }
