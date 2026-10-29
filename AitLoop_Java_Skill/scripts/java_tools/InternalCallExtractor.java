import com.github.javaparser.*;
import com.github.javaparser.ast.*;
import com.github.javaparser.ast.body.*;
import com.github.javaparser.ast.expr.*;
import com.github.javaparser.ast.stmt.*;
import com.github.javaparser.ast.type.*;
import com.github.javaparser.ast.visitor.VoidVisitorAdapter;

import com.github.javaparser.resolution.*;
import com.github.javaparser.resolution.declarations.*;
import com.github.javaparser.resolution.types.*;
import com.github.javaparser.symbolsolver.*;
import com.github.javaparser.symbolsolver.javaparsermodel.JavaParserFacade;
import com.github.javaparser.symbolsolver.resolution.typesolvers.*;

import java.io.*;
import java.net.*;
import java.nio.charset.*;
import java.nio.file.*;
import java.util.*;

public class InternalCallExtractor {

  static boolean isJarPath(String p) {
    if (p == null) return false;
    String s = p.toLowerCase(Locale.ROOT);
    return s.endsWith(".jar");
  }

  static boolean existsFile(String p) {
    try {
      return p != null && new File(p).exists();
    } catch (Exception e) {
      return false;
    }
  }

  static String readFile(String path) throws IOException {
    byte[] bytes = Files.readAllBytes(Paths.get(path));
    return new String(bytes, StandardCharsets.UTF_8);
  }

  static String simpleTypeFromResolved(ResolvedType t) {
    try {
      if (t == null) return "";
      if (t.isArray()) {
        return simpleTypeFromResolved(t.asArrayType().getComponentType()) + "[]";
      }
      if (t.isPrimitive()) {
        return t.asPrimitive().describe();
      }
      if (t.isReferenceType()) {
        String q = t.asReferenceType().getQualifiedName();
        int idx = q.lastIndexOf('.');
        return idx >= 0 ? q.substring(idx + 1) : q;
      }
      String d = t.describe();
      int idx = d.lastIndexOf('.');
      if (idx >= 0) d = d.substring(idx + 1);
      int g = d.indexOf('<');
      if (g >= 0) d = d.substring(0, g);
      return d;
    } catch (Exception e) {
      return "";
    }
  }

  static String simpleType(Type t) {
    if (t == null) return "";
    if (t.isArrayType()) {
      ArrayType at = t.asArrayType();
      return simpleType(at.getComponentType()) + "[]";
    }
    if (t.isClassOrInterfaceType()) {
      ClassOrInterfaceType ct = t.asClassOrInterfaceType();
      return ct.getName().getIdentifier();
    }
    if (t.isPrimitiveType()) {
      return t.asPrimitiveType().asString();
    }
    if (t.isVoidType()) {
      return "void";
    }
    if (t.isVarType()) {
      return "var";
    }
    String s = t.asString();
    int idx = s.lastIndexOf('.');
    if (idx >= 0) s = s.substring(idx + 1);
    int g = s.indexOf('<');
    if (g >= 0) s = s.substring(0, g);
    return s;
  }

  static String apiKeyForCallable(String pseudoPkg, String qualifiedClass, String name, List<String> paramTypes) {
    return pseudoPkg + "::" + qualifiedClass + "#" + name + "(" + String.join(",", paramTypes) + ")";
  }

  static String apiKeyForField(String pseudoPkg, String qualifiedClass, String fieldName) {
    return pseudoPkg + "::" + qualifiedClass + "." + fieldName;
  }

  static String realPkgFromCompilationUnit(CompilationUnit cu) {
    if (cu == null) return "";
    if (cu.getPackageDeclaration().isPresent()) {
      return cu.getPackageDeclaration().get().getNameAsString();
    }
    return "";
  }

  static String stripPackageFromQualifiedName(String qualifiedName) {
    if (qualifiedName == null) return "";
    int idx = qualifiedName.lastIndexOf('.');
    if (idx < 0) return qualifiedName;
    return qualifiedName.substring(idx + 1);
  }

  static String packageFromQualifiedName(String qualifiedName) {
    if (qualifiedName == null) return "";
    int idx = qualifiedName.lastIndexOf('.');
    if (idx < 0) return "";
    return qualifiedName.substring(0, idx);
  }

  static String esc(String s) {
    StringBuilder sb = new StringBuilder();
    for (int i = 0; i < s.length(); i++) {
      char c = s.charAt(i);
      switch (c) {
        case '"': sb.append("\\\""); break;
        case '\\': sb.append("\\\\"); break;
        case '\n': sb.append("\\n"); break;
        case '\r': sb.append("\\r"); break;
        case '\t': sb.append("\\t"); break;
        default:
          if (c < 0x20) sb.append(String.format("\\u%04x", (int) c));
          else sb.append(c);
      }
    }
    return sb.toString();
  }

  @SuppressWarnings("unchecked")
  static String toJson(Object obj) {
    if (obj == null) return "null";
    if (obj instanceof String) return "\"" + esc((String) obj) + "\"";
    if (obj instanceof Number || obj instanceof Boolean) return obj.toString();
    if (obj instanceof Map) {
      StringBuilder sb = new StringBuilder();
      sb.append("{");
      boolean first = true;
      for (Map.Entry<Object, Object> e : ((Map<Object, Object>) obj).entrySet()) {
        if (!first) sb.append(",");
        first = false;
        sb.append(toJson(e.getKey().toString()));
        sb.append(":");
        sb.append(toJson(e.getValue()));
      }
      sb.append("}");
      return sb.toString();
    }
    if (obj instanceof Iterable) {
      StringBuilder sb = new StringBuilder();
      sb.append("[");
      boolean first = true;
      for (Object x : (Iterable<?>) obj) {
        if (!first) sb.append(",");
        first = false;
        sb.append(toJson(x));
      }
      sb.append("]");
      return sb.toString();
    }
    return toJson(obj.toString());
  }

  static class CallVisitor extends VoidVisitorAdapter<Void> {
    final JavaParserFacade facade;
    final String pkgName;
    final String relPath;
    final List<Map<String, Object>> out;

    String currentQualifiedClass = "";
    String currentMemberKey = "";
    int currentMemberStartLine = -1;
    int currentMemberEndLine = -1;

    CallVisitor(JavaParserFacade facade, String pkgName, String relPath, List<Map<String, Object>> out) {
      this.facade = facade;
      this.pkgName = pkgName;
      this.relPath = relPath;
      this.out = out;
    }

    @Override
    public void visit(ClassOrInterfaceDeclaration n, Void arg) {
      String prev = currentQualifiedClass;
      if (prev.isEmpty()) currentQualifiedClass = n.getNameAsString();
      else currentQualifiedClass = prev + "." + n.getNameAsString();
      super.visit(n, arg);
      currentQualifiedClass = prev;
    }

    @Override
    public void visit(EnumDeclaration n, Void arg) {
      String prev = currentQualifiedClass;
      if (prev.isEmpty()) currentQualifiedClass = n.getNameAsString();
      else currentQualifiedClass = prev + "." + n.getNameAsString();
      super.visit(n, arg);
      currentQualifiedClass = prev;
    }

    @Override
    public void visit(MethodDeclaration n, Void arg) {
      String prevMember = currentMemberKey;
      int prevStart = currentMemberStartLine;
      int prevEnd = currentMemberEndLine;
      List<String> paramTypes = new ArrayList<>();
      for (Parameter p : n.getParameters()) {
        // For caller key generation we only need simple names and must be stable.
        // Rely on AST type string (no symbol resolve needed here).
        paramTypes.add(simpleType(p.getType()));
      }
      currentMemberKey = apiKeyForCallable(pkgName, currentQualifiedClass, n.getNameAsString(), paramTypes);
      if (n.getRange().isPresent()) {
        currentMemberStartLine = n.getRange().get().begin.line;
        currentMemberEndLine = n.getRange().get().end.line;
      } else {
        currentMemberStartLine = -1;
        currentMemberEndLine = -1;
      }
      super.visit(n, arg);
      currentMemberKey = prevMember;
      currentMemberStartLine = prevStart;
      currentMemberEndLine = prevEnd;
    }

    @Override
    public void visit(ConstructorDeclaration n, Void arg) {
      String prevMember = currentMemberKey;
      int prevStart = currentMemberStartLine;
      int prevEnd = currentMemberEndLine;
      List<String> paramTypes = new ArrayList<>();
      for (Parameter p : n.getParameters()) {
        paramTypes.add(simpleType(p.getType()));
      }
      currentMemberKey = apiKeyForCallable(pkgName, currentQualifiedClass, "<init>", paramTypes);
      if (n.getRange().isPresent()) {
        currentMemberStartLine = n.getRange().get().begin.line;
        currentMemberEndLine = n.getRange().get().end.line;
      } else {
        currentMemberStartLine = -1;
        currentMemberEndLine = -1;
      }
      super.visit(n, arg);
      currentMemberKey = prevMember;
      currentMemberStartLine = prevStart;
      currentMemberEndLine = prevEnd;
    }

    void emitEdge(String kind, int line, String calleeKey, boolean resolved, String raw) {
      Map<String, Object> item = new LinkedHashMap<>();
      item.put("caller_api_key", currentMemberKey);
      item.put("caller_start_line", currentMemberStartLine);
      item.put("caller_end_line", currentMemberEndLine);
      item.put("callee_api_key", calleeKey);
      item.put("resolved", resolved);
      item.put("kind", kind);
      item.put("call_site_file", relPath);
      item.put("call_site_line", line);
      item.put("raw_expr", raw);
      out.add(item);
    }


    @Override
    public void visit(MethodCallExpr n, Void arg) {
      super.visit(n, arg);
      if (currentMemberKey.isEmpty() || currentQualifiedClass.isEmpty()) return;
      int line = n.getRange().isPresent() ? n.getRange().get().begin.line : -1;
      String raw = n.toString();

      try {
        ResolvedMethodDeclaration rmd = n.resolve();
        String declaringQn = rmd.declaringType().getQualifiedName();
        String calleePkg = packageFromQualifiedName(declaringQn);
        String qcls = stripPackageFromQualifiedName(declaringQn);
        List<String> pts = new ArrayList<>();
        for (int i = 0; i < rmd.getNumberOfParams(); i++) {
          pts.add(simpleTypeFromResolved(rmd.getParam(i).getType()));
        }
        String callee = apiKeyForCallable(calleePkg, qcls, rmd.getName(), pts);
        emitEdge("method_call", line, callee, true, raw);
      } catch (Exception e) {
        emitEdge("method_call", line, "", false, raw);
      }
    }

    @Override
    public void visit(ObjectCreationExpr n, Void arg) {
      super.visit(n, arg);
      if (currentMemberKey.isEmpty() || currentQualifiedClass.isEmpty()) return;
      int line = n.getRange().isPresent() ? n.getRange().get().begin.line : -1;
      String raw = n.toString();

      try {
        ResolvedConstructorDeclaration rcd = n.resolve();
        String declaringQn = rcd.declaringType().getQualifiedName();
        String calleePkg = packageFromQualifiedName(declaringQn);
        String qcls = stripPackageFromQualifiedName(declaringQn);
        List<String> pts = new ArrayList<>();
        for (int i = 0; i < rcd.getNumberOfParams(); i++) {
          pts.add(simpleTypeFromResolved(rcd.getParam(i).getType()));
        }
        String callee = apiKeyForCallable(calleePkg, qcls, "<init>", pts);
        emitEdge("ctor_call", line, callee, true, raw);
      } catch (Exception e) {
        emitEdge("ctor_call", line, "", false, raw);
      }
    }

    @Override
    public void visit(FieldAccessExpr n, Void arg) {
      super.visit(n, arg);
      if (currentMemberKey.isEmpty() || currentQualifiedClass.isEmpty()) return;
      int line = n.getRange().isPresent() ? n.getRange().get().begin.line : -1;
      String raw = n.toString();

      try {
        ResolvedValueDeclaration rvd = n.resolve();
        if (rvd instanceof ResolvedFieldDeclaration) {
          ResolvedFieldDeclaration rfd = (ResolvedFieldDeclaration) rvd;
          String declaringQn = rfd.declaringType().getQualifiedName();
          String calleePkg = packageFromQualifiedName(declaringQn);
          String qcls = stripPackageFromQualifiedName(declaringQn);
          String callee = apiKeyForField(calleePkg, qcls, rfd.getName());
          emitEdge("field_access", line, callee, true, raw);
        }
      } catch (Exception e) {
        emitEdge("field_access", line, "", false, raw);
      }
    }

    @Override
    public void visit(NameExpr n, Void arg) {
      super.visit(n, arg);
      if (currentMemberKey.isEmpty() || currentQualifiedClass.isEmpty()) return;
      int line = n.getRange().isPresent() ? n.getRange().get().begin.line : -1;
      String raw = n.toString();

      try {
        ResolvedValueDeclaration rvd = n.resolve();
        if (rvd instanceof ResolvedFieldDeclaration) {
          ResolvedFieldDeclaration rfd = (ResolvedFieldDeclaration) rvd;
          String declaringQn = rfd.declaringType().getQualifiedName();
          String calleePkg = packageFromQualifiedName(declaringQn);
          String qcls = stripPackageFromQualifiedName(declaringQn);
          String callee = apiKeyForField(calleePkg, qcls, rfd.getName());
          emitEdge("field_access", line, callee, true, raw);
        }
      } catch (Exception e) {
        // ignore unresolved
      }
    }

    @Override
    public void visit(ExplicitConstructorInvocationStmt n, Void arg) {
      super.visit(n, arg);
      if (currentMemberKey.isEmpty() || currentQualifiedClass.isEmpty()) return;
      int line = n.getRange().isPresent() ? n.getRange().get().begin.line : -1;
      String raw = n.toString();

      try {
        ResolvedConstructorDeclaration rcd = n.resolve();
        String declaringQn = rcd.declaringType().getQualifiedName();
        String calleePkg = packageFromQualifiedName(declaringQn);
        String qcls = stripPackageFromQualifiedName(declaringQn);
        List<String> pts = new ArrayList<>();
        for (int i = 0; i < rcd.getNumberOfParams(); i++) {
          pts.add(simpleTypeFromResolved(rcd.getParam(i).getType()));
        }
        String callee = apiKeyForCallable(calleePkg, qcls, "<init>", pts);
        emitEdge("explicit_ctor", line, callee, true, raw);
      } catch (Exception e) {
        emitEdge("explicit_ctor", line, "", false, raw);
      }
    }
  }

  public static void main(String[] args) throws Exception {
    if (args.length < 3) {
      System.err.println("Usage: InternalCallExtractor <java_file> <rel_path> <source_root1> [source_root2 ...]");
      System.exit(2);
    }
    String filePath = args[0];
    String relPath = args[1];

    List<String> roots = new ArrayList<>();

    List<String> cpEntries = new ArrayList<>();
    boolean inCp = false;
    for (int i = 2; i < args.length; i++) {
      if (args[i].equals("--cp")) {
        inCp = true;
        continue;
      }
      if (!inCp) roots.add(args[i]);
      else cpEntries.add(args[i]);
    }

    String src = readFile(filePath);

    CombinedTypeSolver typeSolver = new CombinedTypeSolver();
    typeSolver.add(new ReflectionTypeSolver());
    for (String r : roots) {
      try {
        typeSolver.add(new JavaParserTypeSolver(new File(r)));
      } catch (Exception e) {
        // ignore
      }
    }

    // Optional: classpath entries.
    // We add jar entries via JarTypeSolver to improve resolution of third-party types.
    // Non-jar entries are ignored.
    for (String cp : cpEntries) {
      if (!existsFile(cp)) continue;
      try {
        if (isJarPath(cp)) {
          typeSolver.add(new JarTypeSolver(cp));
        }
      } catch (Exception e) {
        // ignore broken cp entries
      }
    }

    ParserConfiguration cfg = new ParserConfiguration();
    cfg.setSymbolResolver(new JavaSymbolSolver(typeSolver));
    cfg.setLanguageLevel(ParserConfiguration.LanguageLevel.BLEEDING_EDGE);
    JavaParser parser = new JavaParser(cfg);

    ParseResult<CompilationUnit> pr = parser.parse(src);
    if (!pr.isSuccessful() || !pr.getResult().isPresent()) {
      System.out.print("[]");
      return;
    }

    CompilationUnit cu = pr.getResult().get();
    String pkgName = realPkgFromCompilationUnit(cu);

    JavaParserFacade facade = JavaParserFacade.get(typeSolver);

    List<Map<String, Object>> out = new ArrayList<>();
    CallVisitor v = new CallVisitor(facade, pkgName, relPath, out);
    v.visit(cu, null);

    System.out.print(toJson(out));
  }
}
