import com.github.javaparser.JavaParser;
import com.github.javaparser.ParseResult;
import com.github.javaparser.ParserConfiguration;
import com.github.javaparser.Position;
import com.github.javaparser.ast.CompilationUnit;
import com.github.javaparser.ast.ImportDeclaration;
import com.github.javaparser.ast.Node;
import com.github.javaparser.ast.body.CallableDeclaration;
import com.github.javaparser.ast.body.ClassOrInterfaceDeclaration;
import com.github.javaparser.ast.body.ConstructorDeclaration;
import com.github.javaparser.ast.body.EnumDeclaration;
import com.github.javaparser.ast.body.FieldDeclaration;
import com.github.javaparser.ast.body.MethodDeclaration;
import com.github.javaparser.ast.body.Parameter;
import com.github.javaparser.ast.body.TypeDeclaration;
import com.github.javaparser.ast.body.VariableDeclarator;
import com.github.javaparser.ast.expr.AnnotationExpr;
import com.github.javaparser.ast.expr.MethodCallExpr;
import com.github.javaparser.ast.expr.ObjectCreationExpr;
import com.github.javaparser.ast.stmt.BlockStmt;
import com.github.javaparser.ast.type.ClassOrInterfaceType;
import com.github.javaparser.ast.type.ReferenceType;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Optional;
import javax.xml.stream.XMLOutputFactory;
import javax.xml.stream.XMLStreamWriter;

/** Read-only JavaParser bridge used by the java-repo-api-completion skill. */
public final class JavaSkillAst {
  private static XMLStreamWriter out;
  private static int lineShift = 0;

  private static void attr(String key, Object value) throws Exception {
    out.writeAttribute(key, String.valueOf(value));
  }

  private static void text(String key, String value) throws Exception {
    out.writeStartElement(key);
    out.writeCharacters(value == null ? "" : value);
    out.writeEndElement();
  }

  private static String owner(Node node) {
    ArrayList<String> names = new ArrayList<>();
    for (Node parent = node.getParentNode().orElse(null);
        parent != null;
        parent = parent.getParentNode().orElse(null)) {
      if (parent instanceof TypeDeclaration) {
        names.add(0, ((TypeDeclaration<?>) parent).getNameAsString());
      }
    }
    return String.join(".", names);
  }

  private static void range(Node node) throws Exception {
    Position begin = node.getBegin().orElse(new Position(1, 1));
    Position end = node.getEnd().orElse(begin);
    attr("start_line", begin.line - lineShift);
    attr("start_column", begin.column);
    attr("end_line", end.line - lineShift);
    attr("end_column", end.column);
  }

  private static String receiverType(CallableDeclaration<?> callable, String scope) {
    for (Parameter parameter : callable.getParameters()) {
      if (parameter.getNameAsString().equals(scope)) {
        return parameter.getTypeAsString();
      }
    }
    for (VariableDeclarator variable : callable.findAll(VariableDeclarator.class)) {
      if (variable.getNameAsString().equals(scope)
          && variable.findAncestor(CallableDeclaration.class).orElse(null) == callable) {
        return variable.getTypeAsString();
      }
    }
    return "";
  }

  private static void emitCall(CallableDeclaration<?> callable, MethodCallExpr call)
      throws Exception {
    String receiver = call.getScope().map(Object::toString).orElse("");
    out.writeStartElement("call");
    attr("name", call.getNameAsString());
    attr("receiver", receiver);
    attr("receiver_type", receiverType(callable, receiver));
    attr("constructor", false);
    attr("argument_count", call.getArguments().size());
    range(call);
    text("expression", call.toString());
    for (Node argument : call.getArguments()) {
      text("argument", argument.toString());
    }
    out.writeEndElement();
  }

  private static void emitCall(CallableDeclaration<?> callable, ObjectCreationExpr call)
      throws Exception {
    out.writeStartElement("call");
    attr("name", call.getType().getNameAsString());
    attr("receiver", call.getTypeAsString());
    attr("receiver_type", call.getTypeAsString());
    attr("constructor", true);
    attr("argument_count", call.getArguments().size());
    range(call);
    text("expression", call.toString());
    for (Node argument : call.getArguments()) {
      text("argument", argument.toString());
    }
    out.writeEndElement();
  }

  private static void emitCallable(CallableDeclaration<?> callable) throws Exception {
    String callableOwner = owner(callable);
    String name = callable.getNameAsString();
    out.writeStartElement("api");
    attr("api_type", callable instanceof ConstructorDeclaration ? "constructor" : "method");
    attr("name", name);
    attr("owner_class", callableOwner);
    attr("qualified_name", callableOwner.isEmpty() ? name : callableOwner + "." + name);
    attr("arity", callable.getParameters().size());
    range(callable);

    Optional<BlockStmt> body = Optional.empty();
    if (callable instanceof MethodDeclaration) {
      body = ((MethodDeclaration) callable).getBody();
    } else if (callable instanceof ConstructorDeclaration) {
      body = Optional.of(((ConstructorDeclaration) callable).getBody());
    }
    if (body.isPresent()) {
      Position begin = body.get().getBegin().orElse(new Position(1, 1));
      Position end = body.get().getEnd().orElse(begin);
      attr("body_start_line", begin.line - lineShift);
      attr("body_start_column", begin.column);
      attr("body_end_line", end.line - lineShift);
      attr("body_end_column", end.column);
    }

    text("signature", callable.getDeclarationAsString(true, true, true));
    text("source", callable.toString());
    text("docstring", callable.getJavadocComment().map(Object::toString).orElse(""));
    for (AnnotationExpr annotation : callable.getAnnotations()) {
      text("annotation", annotation.toString());
    }
    for (ReferenceType thrown : callable.getThrownExceptions()) {
      text("throws", thrown.asString());
    }
    for (MethodCallExpr call : callable.findAll(MethodCallExpr.class)) {
      if (call.findAncestor(CallableDeclaration.class).orElse(null) == callable) {
        emitCall(callable, call);
      }
    }
    for (ObjectCreationExpr call : callable.findAll(ObjectCreationExpr.class)) {
      if (call.findAncestor(CallableDeclaration.class).orElse(null) == callable) {
        emitCall(callable, call);
      }
    }
    out.writeEndElement();
  }

  private static void emitField(FieldDeclaration field) throws Exception {
    String fieldOwner = owner(field);
    for (VariableDeclarator variable : field.getVariables()) {
      out.writeStartElement("api");
      attr("api_type", "field");
      attr("name", variable.getNameAsString());
      attr("owner_class", fieldOwner);
      attr(
          "qualified_name",
          fieldOwner.isEmpty()
              ? variable.getNameAsString()
              : fieldOwner + "." + variable.getNameAsString());
      attr("arity", -1);
      range(variable);
      text("signature", field.getModifiers() + " " + variable.getTypeAsString() + " " + variable.getNameAsString());
      text("source", field.toString());
      text("docstring", field.getJavadocComment().map(Object::toString).orElse(""));
      out.writeEndElement();
    }
  }

  private static void emitType(TypeDeclaration<?> type) throws Exception {
    String typeOwner = owner(type);
    out.writeStartElement("class");
    attr("name", type.getNameAsString());
    attr("owner_class", typeOwner);
    attr("qualified_name", typeOwner.isEmpty() ? type.getNameAsString() : typeOwner + "." + type.getNameAsString());
    attr("kind", type.getClass().getSimpleName());
    range(type);
    if (type instanceof ClassOrInterfaceDeclaration) {
      ClassOrInterfaceDeclaration declaration = (ClassOrInterfaceDeclaration) type;
      for (ClassOrInterfaceType parent : declaration.getExtendedTypes()) {
        text("parent", parent.asString());
      }
      for (ClassOrInterfaceType parent : declaration.getImplementedTypes()) {
        text("parent", parent.asString());
      }
    } else if (type instanceof EnumDeclaration) {
      for (ClassOrInterfaceType parent : ((EnumDeclaration) type).getImplementedTypes()) {
        text("parent", parent.asString());
      }
    }
    out.writeEndElement();
  }

  private static void emit(CompilationUnit unit) throws Exception {
    text("package", unit.getPackageDeclaration().map(x -> x.getNameAsString()).orElse(""));
    for (ImportDeclaration item : unit.getImports()) {
      text("import", item.toString().trim());
    }
    for (TypeDeclaration<?> type : unit.findAll(TypeDeclaration.class)) {
      emitType(type);
    }
    for (FieldDeclaration field : unit.findAll(FieldDeclaration.class)) {
      emitField(field);
    }
    for (CallableDeclaration<?> callable : unit.findAll(CallableDeclaration.class)) {
      emitCallable(callable);
    }
  }

  public static void main(String[] args) throws Exception {
    JavaParser parser = new JavaParser(
        new ParserConfiguration().setLanguageLevel(ParserConfiguration.LanguageLevel.BLEEDING_EDGE));
    out = XMLOutputFactory.newFactory().createXMLStreamWriter(System.out, "UTF-8");
    out.writeStartDocument("UTF-8", "1.0");
    out.writeStartElement("units");
    for (int index = 1; index < args.length; index++) {
      String source = Files.readString(Path.of(args[index]), StandardCharsets.UTF_8);
      out.writeStartElement("unit");
      attr("index", index - 1);
      lineShift = args[0].equals("file") ? 0 : 1;
      String parseSource = lineShift == 0 ? source : "class __SkillSnippet {\n" + source + "\n}";
      ParseResult<CompilationUnit> parsed = parser.parse(parseSource);
      if (parsed.isSuccessful() && parsed.getResult().isPresent()) {
        emit(parsed.getResult().get());
      } else {
        text("parse_error", parsed.getProblems().toString());
      }
      out.writeEndElement();
    }
    out.writeEndElement();
    out.writeEndDocument();
    out.flush();
  }
}
